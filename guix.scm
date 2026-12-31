;;; Local checkout recipe; no remote taosc-llm release is assumed.

(use-modules (gnu packages check)
             (gnu packages compression)
             (gnu packages base)
             (gnu packages commencement)
             (gnu packages patchutils)
             (gnu packages python-build)
             (guix build-system pyproject)
             (guix build-system trivial)
             (guix download)
             (guix gexp)
             ((guix licenses) #:prefix license:)
             (guix packages)
             (guix utils)
             (loftix fuzzing)
             ((loftix synthesis) #:select (taosc))
             (srfi srfi-1)
             (srfi srfi-13))

(define package-directory (canonicalize-path (dirname (current-filename))))
(define checkout-directory
  (canonicalize-path (string-append package-directory "/../..")))

;; This file imports only the exact Node/Ghidra origins and the reviewed REA
;; manifests/closure, never its development directory or npm installation.
(primitive-load (string-append package-directory "/static-runtime.scm"))

;; Only these three reviewed files enter the SDK derivation. The development
;; npm cache and node_modules are never source inputs.
(define sdk-directory (string-append package-directory "/thirdparty/pi"))
(define sdk-tarballs
  (primitive-load (string-append sdk-directory "/npm-closure.scm")))

(define pi-sdk
  (package
    (name "taosc-llm-pi-sdk")
    (version "1.4.0")
    (source #f)
    (build-system trivial-build-system)
    (arguments
     (list
      #:modules '((guix build utils))
      #:builder
      #~(begin
          (use-modules (guix build utils))
          (setenv "PATH" (string-append #$tar "/bin:" #$gzip "/bin"))
          (mkdir-p #$output)
          (copy-file #$(local-file (string-append sdk-directory "/package.json"))
                     (string-append #$output "/package.json"))
          (copy-file #$(local-file (string-append sdk-directory "/package-lock.json"))
                     (string-append #$output "/package-lock.json"))
          ;; The lock's complete hoisted/nested layout is explicit. Extract only:
          ;; no npm resolution, lifecycle hooks, native builds or network calls.
          (for-each
           (lambda (relative archive)
             (let ((destination (string-append #$output "/" relative)))
               (mkdir-p destination)
               (invoke "tar" "--extract" "--gzip" "--file" archive
                       "--directory" destination "--strip-components=1"
                       "--no-same-owner")))
           '#$(map car sdk-tarballs)
           (list #$@(map cadr sdk-tarballs))))))
    (home-page "https://github.com/earendil-works/pi")
    (synopsis "Pinned offline Pi SDK dependency tree")
    (description
     "The exact npm lockfile dependency tree for Pi SDK 1.4.0, assembled from
integrity-bound registry tarballs without running package lifecycle scripts.
This package supplies SDK imports, not npm CLI executable shims.")
    (license (list license:expat license:asl2.0 license:isc license:bsd-3
                   license:bsd-0 license:unlicense license:blue-oak1.0.0))))

(define (source-file? file stat)
  (not (or (member (basename file)
                   '(".git" ".venv" ".env" "build" "dist" "__pycache__"
                     ".pytest_cache" ".ruff_cache" ".mypy_cache"
                     "node_modules" ".npm" "scratch" "workdir" "workdirs"))
           (string-prefix? ".env." (basename file))
           (string-suffix? ".egg-info" file)
           (string-suffix? ".pyc" file))))

;; Guix sources are world-readable. Never recursively copy a development
;; directory: it can acquire credentials/workdirs independently of this recipe.
(define (taosc-source-file? file stat)
  (let ((relative (if (string=? file package-directory)
                      ""
                      (string-drop file (+ 1 (string-length package-directory))))))
    (or (member relative '("" "pyproject.toml" "README.md" "LICENSE" "uv.lock"
                           "src" "src/taosc_llm" "tests"
                           "src/taosc_llm/pi" "src/taosc_llm/prompts"
                           "src/taosc_llm/no_llm" "src/taosc_llm/incremental"))
        (member relative '("src/taosc_llm/runtime.c"
                           "src/taosc_llm/pi/adapter.mjs"
                           "src/taosc_llm/prompts/system.txt"))
        (and (or (string-prefix? "src/taosc_llm/" relative)
                 (string-prefix? "tests/" relative))
             (string-suffix? ".py" relative)))))

(define local-stacktrace
  (package
    (inherit aflplusplus-for-binradar-stacktrace)
    (arguments
     (substitute-keyword-arguments
         (package-arguments aflplusplus-for-binradar-stacktrace)
       ((#:phases phases)
        #~(modify-phases #$phases
            (add-after 'install 'install-observer-qasan-sibling
              (lambda _
                (symlink "../lib/afl/libqasan.so"
                         (string-append #$output "/bin/libqasan.so"))))))))))

;; The pinned Loftix package supplies the native dependency closure, but this
;; stage uses the current checkout's parser, metadata API and runtime resources.
;; Its Python inputs must propagate: BinRadar normally wraps only its own CLIs.
(define local-binradar
  (package
    (inherit binradar)
    (version "0.5.4")
    (source
     (local-file checkout-directory "binradar-local-source"
       #:recursive? #t
       #:select? (lambda (file stat)
                   (or (string=? file checkout-directory)
                       (let ((relative
                              (string-drop file
                                           (+ 1 (string-length checkout-directory)))))
                         (and (source-file? file stat)
                              (or (member relative
                                          '("pyproject.toml" "README.md" "LICENSE"
                                            "binradar" "resources"
                                            "resources/patches"
                                            "resources/patches/brpatch.c"
                                            "resources/patches/brpatch-cached.c"
                                            "resources/patches/br-observation.h"
                                            "resources/patches/br_general_patch.c"
                                            "resources/patches/br-lifetime.h"))
                                  (string-prefix? "binradar/" relative))))))))
    (arguments
     (substitute-keyword-arguments (package-arguments binradar)
       ((#:phases phases)
        #~(modify-phases #$phases
            ;; Older channels patch files outside this checkout's package.
            ;; Use the installed Python helper and preserve tool overrides.
            (replace 'patch-paths
              (lambda* (#:key inputs #:allow-other-keys)
                (define (program name)
                  (search-input-file inputs (string-append "bin/" name)))
                (substitute* "binradar/paths.py"
                  (("^(TRACER_BIN|SOLVER_SMT_BIN|SOLVER_FUZZY_BIN|OBJDUMP_BIN|NM_BIN|LDD_BIN) = .*" _ key)
                   (simple-format #f "~a = ~s\n" key
                     (program (assoc-ref '(("TRACER_BIN" . "qemu-x86_64")
                                           ("SOLVER_SMT_BIN" . "solver-smt")
                                           ("SOLVER_FUZZY_BIN" . "solver-fuzzy")
                                           ("OBJDUMP_BIN" . "objdump")
                                           ("NM_BIN" . "nm")
                                           ("LDD_BIN" . "ldd")) key))))
                  (("^AFL_FUZZ_BIN = .*")
                   (simple-format #f "AFL_FUZZ_BIN = ~s\n"
                     (string-append #$aflplusplus-for-binradar "/bin/afl-fuzz")))
                  (("^AFL_SUPPORT_DIR = .*")
                   (simple-format #f "AFL_SUPPORT_DIR = ~s\n"
                     (string-append #$aflplusplus-for-binradar "/bin")))
                  (("^QASAN_QEMU_BIN = .*")
                   (string-append "QASAN_QEMU_BIN = os.environ.get(\"BINRADAR_QASAN_QEMU\") or \""
                                  #$local-stacktrace "/bin/afl-qemu-trace\"\n"))
                  (("^LOFTIX_DIR = .*")
                   "LOFTIX_DIR = os.environ.get('BINRADAR_LOG_DIR', '.')\n")
                  (("^BENCHMARK_SCRIPTS = .*")
                   (simple-format #f "BENCHMARK_SCRIPTS = Path(~s)\n"
                     (search-input-directory inputs "share/binradar/benchmarks/scripts")))
                  (("^BRPATCH_SOURCE = .*\n")
                   (string-append "BRPATCH_SOURCE = Path(\"" #$output
                                  "/share/binradar/brpatch.c\")\n"))
                  (("^BRPATCH_CACHED_SOURCE = .*\n")
                   (string-append "BRPATCH_CACHED_SOURCE = Path(\"" #$output
                                  "/share/binradar/brpatch-cached.c\")\n"))
                  (("^(BR_OBSERVATION_SOURCE|BR_GENERAL_SOURCE|BR_LIFETIME_SOURCE) = .*\n" _ key)
                   (simple-format #f "~a = Path(~s)\n" key
                     (string-append #$output "/share/binradar/"
                       (assoc-ref '(("BR_OBSERVATION_SOURCE" . "br-observation.h")
                                    ("BR_GENERAL_SOURCE" . "br_general_patch.c")
                                    ("BR_LIFETIME_SOURCE" . "br-lifetime.h")) key))))
                  (("_guix_e9_bin_dir\\(\\) / name")
                   (string-append "Path(\"" #$e9patch "/bin\") / name")))
                (substitute* "binradar/binradar_setup.py"
                  (("^( *) shutil.copy\\(.*, (.*)\\)" cp indent dest)
                   (simple-format #f "~a\n~a os.chmod(~a, 0o644)" cp indent dest))
                  (("\"just\"") (simple-format #f "~s" (program "just")))
                  (("\"objdump\"") (simple-format #f "~s" (program "objdump"))))))
            (add-after 'install 'install-runtime-resources
              (lambda _
                (for-each
                 (lambda (file)
                   (install-file file (string-append #$output "/share/binradar")))
                 '("resources/patches/brpatch.c"
                   "resources/patches/brpatch-cached.c"
                   "resources/patches/br-observation.h"
                   "resources/patches/br_general_patch.c"
                   "resources/patches/br-lifetime.h"))))
            (add-after 'wrap 'wrap-selector-native-runtime
              (lambda _
                (wrap-program (string-append #$output "/bin/binradar-select-patch")
                  `("PATH" = (,(string-append #$gcc-toolchain "/bin")
                               ,(string-append #$binutils "/bin")
                               ,(string-append #$e9patch "/bin")
                               ,(string-append #$taosc "/bin")
                               ,(string-append #$coreutils "/bin")
                               ,(string-append #$grep "/bin")
                               ,(string-append #$sed "/bin")
                               ,(string-append #$bash-minimal "/bin")))
                  `("E9TOOL" = (,(string-append #$e9patch "/bin/e9tool")))
                  `("E9COMPILE" = (,(string-append #$e9patch "/bin/e9compile")))
                  `("C_INCLUDE_PATH" = (,(string-append #$gcc-toolchain "/include")))
                  `("LIBRARY_PATH" = (,(string-append #$gcc-toolchain "/lib"))))))))))
    (inputs
     (modify-inputs (package-inputs binradar)
       (prepend taosc gcc-toolchain coreutils grep sed bash-minimal)
       (delete "binradar-utils")
       (replace "aflplusplus-for-binradar-stacktrace" local-stacktrace)))
    (propagated-inputs
     (append (package-propagated-inputs binradar)
             (filter (lambda (input)
                       (string-prefix? "python-" (car input)))
                     (package-inputs binradar))
             (list (list "python-pytest" python-pytest))))))

(package
  (name "taosc-llm")
  (version "0.3.4")
  (source (local-file package-directory "taosc-llm-source"
            #:recursive? #t #:select? taosc-source-file?))
  (build-system pyproject-build-system)
  (arguments
   (list #:phases
         #~(modify-phases %standard-phases
             (add-before 'check 'enable-native-tests
               (lambda _
                 (setenv "E9TOOL" (string-append #$e9patch "/bin/e9tool"))
                 (setenv "E9COMPILE" (string-append #$e9patch "/bin/e9compile"))
                 (setenv "TAOSC_LLM_NODE" (string-append #$analysis-node "/bin/node"))
                 (setenv "TAOSC_LLM_PI_SDK_ROOT" #$pi-sdk)))
             (add-after 'install 'install-sdk-root
               (lambda _
                 (mkdir-p (string-append #$output "/share/taosc-llm"))
                 (symlink #$pi-sdk
                          (string-append #$output "/share/taosc-llm/pi-sdk"))))
             (add-after 'wrap 'wrap-pi-runtime
               (lambda _
                 (for-each
                  (lambda (program)
                    (wrap-program (string-append #$output "/bin/" program)
                      `("PATH" = (,(string-append #$gcc-toolchain "/bin")
                                   ,(string-append #$binutils "/bin")
                                   ,(string-append #$e9patch "/bin")
                                   ,(string-append #$coreutils "/bin")
                                   ,(string-append #$grep "/bin")
                                   ,(string-append #$sed "/bin")
                                   ,(string-append #$bash-minimal "/bin")
                                   ,(string-append #$analysis-node "/bin")
                                   ,(string-append #$analysis-jdk "/bin")
                                   ,(string-append #$rea-runtime "/bin")))
                      `("E9TOOL" = (,(string-append #$e9patch "/bin/e9tool")))
                      `("E9COMPILE" = (,(string-append #$e9patch "/bin/e9compile")))
                      `("TAOSC_LLM_REA" = (,(string-append #$rea-runtime "/bin/rea")))
                      `("JAVA_HOME" = (,#$analysis-jdk))
                      `("GHIDRA_INSTALL_DIR" =
                        (,(string-append #$ghidra-runtime "/share/ghidra")))
                      `("C_INCLUDE_PATH" = (,(string-append #$gcc-toolchain "/include")))
                      `("LIBRARY_PATH" = (,(string-append #$gcc-toolchain "/lib")))
                      `("TAOSC_LLM_NODE" = (,(string-append #$analysis-node "/bin/node")))
                      `("TAOSC_LLM_PI_SDK_ROOT" =
                        (,(string-append #$output "/share/taosc-llm/pi-sdk")))))
                  '("taosc-llm" "taosc-llm-run" "taosc-llm-no-llm"
                    "taosc-llm-setup" "taosc-llm-evaluate" "taosc-llm-fixture"
                    "taosc-llm-gpe")))))))
  (inputs (list analysis-node pi-sdk rea-runtime ghidra-runtime
                `(,openjdk21 "jdk") gcc-toolchain binutils e9patch
                coreutils grep sed bash-minimal))
  (native-inputs (list python-setuptools python-pytest gcc-toolchain e9patch))
  (propagated-inputs (list local-binradar))
  (supported-systems '("x86_64-linux"))
  (home-page "https://github.com/UNIST-LOFT/binradar")
  (synopsis "Prepare, evaluate and refine ERM binary guards with isolated Pi sessions")
  (description
   "The setup command freezes host-selected artifacts, captures and REA/Ghidra
static views into an immutable dataset.  Evaluation reuses exact ordered captures
or executes concrete cases in isolated host workers.  Pi SDK 1.4.0 proposes and
refines ERM generic or ERM CWE-805 guards using explicit provider configuration;
it never owns native execution or establishes repair correctness.  The fixture
command supplies a harmless runtime acceptance subject.")
  (license license:gpl2))
