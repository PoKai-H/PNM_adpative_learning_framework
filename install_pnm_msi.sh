#!/usr/bin/env bash
#==========================================================================
#  install_pnm_msi.sh
#
#  Builds the libraries needed by MUMPS (BLAS, LAPACK, METIS, SCOTCH),
#  builds sequential MUMPS 5.6.0, then clones and builds the PNM code
#      https://github.com/jingxuandeng/karst-3.0-fracture-redissolution
#
#  Written for MSI (UMN) but works on any Linux box with gcc/gfortran.
#
#  Quick start (on an MSI login node, or better an interactive job):
#      bash install_pnm_msi.sh                        # asks for the branch
#      bash install_pnm_msi.sh --branch rediss-lagged-precipitation
#      bash install_pnm_msi.sh --help
#
#  Result (default --prefix is ./pnm_install):
#      <prefix>/Libraries/lib/{libblas.a,liblapack.a}
#      <prefix>/Libraries/metis-5.1.0/install/{lib,include}
#      <prefix>/Libraries/scotch_6.0.8/{lib,include}
#      <prefix>/Libraries/MUMPS_5.6.0/{lib,include,libseq}
#      <prefix>/karst-3.0-fracture-redissolution[_<branch>]/bin/karst
#
#  Steps that already finished are skipped when you re-run the script,
#  so after fixing a problem just run it again (use --force to rebuild).
#==========================================================================
set -euo pipefail

#---------------------------- defaults ------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="$PWD/pnm_install"
TARBALL_DIR=""                               # set with --tarballs
FALLBACK_TARBALL_DIR="$SCRIPT_DIR/TarBalls"  # used only if a download fails
TEMPLATE_DIR="$SCRIPT_DIR/repo_templates"   # fallback if the repo has no templates
REPO_URL="https://github.com/jingxuandeng/karst-3.0-fracture-redissolution"
BRANCH=""
CLONE_DIR=""
JOBS="${JOBS:-4}"
ORDERINGS="pord metis scotch"
MODULES=""
SKIP_LIBS=0
SKIP_PNM=0
FORCE=0

CC="${CC:-gcc}"
CXX="${CXX:-g++}"
FC="${FC:-gfortran}"

BRANCH_CHOICES=("main" "rediss-lagged-precipitation")

# Source archives: <name> <file pattern in TARBALL_DIR> <download URL>
#   Official sources are downloaded by default.  With --tarballs DIR the
#   archives in DIR are used first.  If a download fails, <script dir>/TarBalls
#   is tried as a last resort.
BLAS_GLOB="blas-3.12.0.t*";            BLAS_URL="https://www.netlib.org/blas/blas-3.12.0.tgz"
LAPACK_GLOB="lapack-3.12.0.tar*";      LAPACK_URL="https://github.com/Reference-LAPACK/lapack/archive/v3.12.0/lapack-3.12.0.tar.gz"
METIS_GLOB="metis-5.1.0.tar*";         METIS_URL="https://karypis.github.io/glaros/files/sw/metis/metis-5.1.0.tar.gz"
SCOTCH_GLOB="scotch*6*0*8*.tar*";      SCOTCH_URL="https://gitlab.inria.fr/scotch/scotch/-/archive/v6.0.8/scotch-v6.0.8.tar.gz"
MUMPS_GLOB="MUMPS_5.6.0.*";            MUMPS_URL="https://mumps-solver.org/MUMPS_5.6.0.tar.gz"

#---------------------------- helpers -------------------------------------
usage() {
cat <<EOF
Usage: bash $(basename "$0") [options]

  --branch NAME     PNM branch to build: main | rediss-lagged-precipitation
                    (asked interactively if omitted)
  --prefix DIR      install root (default: ./pnm_install)
                    libraries go to DIR/Libraries, the code to DIR/<repo>
  --clone-dir DIR   where to clone the PNM code
                    (default: DIR/karst-3.0-fracture-redissolution[_<branch>])
  --tarballs DIR    use source archives from DIR instead of downloading
                    (anything not found there is still downloaded)
  --jobs N          parallel make jobs (default: $JOBS)
  --orderings "..." MUMPS orderings, any of: pord metis scotch
                    (default: "$ORDERINGS")
  --modules "..."   MSI modules to load first, e.g. --modules "gcc/13.1.0 cmake"
  --skip-libs       do not build libraries (reuse those in DIR/Libraries)
  --skip-pnm        only build the libraries (do not clone/build the PNM code)
  --force           rebuild everything even if it was built before
  -h, --help        show this help

Environment overrides: CC CXX FC (default gcc g++ gfortran)
EOF
}

log()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
info() { printf '    %s\n' "$*"; }
warn() { printf '\033[1;33mWARNING:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

need() { command -v "$1" >/dev/null 2>&1 || die "'$1' not found. $2"; }

# Run a build step, logging to a file; show the log tail on failure.
run_logged() {
  local logfile="$1"; shift
  info "log: $logfile"
  if ! "$@" >"$logfile" 2>&1; then
    tail -n 40 "$logfile" >&2
    die "step failed, see full log: $logfile"
  fi
}

# Find an archive (--tarballs DIR, earlier download) or download it.  Prints path.
find_or_download() {
  local glob="$1" url="$2" f ok=0
  for f in ${TARBALL_DIR:+"$TARBALL_DIR"/$glob} "$DL_DIR"/$glob; do
    [[ -f "$f" ]] && { echo "$f"; return; }
  done
  f="$DL_DIR/$(basename "$url")"
  info "downloading $url" >&2
  if command -v curl >/dev/null; then
    curl -fL --retry 3 -o "$f.part" "$url" >&2 && ok=1
  else
    wget -O "$f.part" "$url" >&2 && ok=1
  fi
  if [[ $ok -eq 1 ]]; then mv "$f.part" "$f"; echo "$f"; return; fi
  rm -f "$f.part"
  for f in "$FALLBACK_TARBALL_DIR"/$glob; do
    [[ -f "$f" ]] && { warn "download failed, using $f" ; echo "$f"; return; }
  done
  die "download failed: $url  (put the archive in a folder and pass --tarballs DIR)"
}

# Unpack an archive (whose top folder name may vary) into exactly $2.
extract_to() {
  local archive="$1" dest="$2" tmp top tarq=()
  tmp="$(mktemp -d "$LIBROOT/.extract.XXXXXX")"
  # GNU tar (Linux): hide warnings about metadata added by macOS tar.
  [[ "$(tar --version 2>/dev/null)" == *'GNU tar'* ]] && tarq=(--warning=no-unknown-keyword)
  case "$archive" in
    *.zip)             unzip -q "$archive" -d "$tmp" ;;
    *.tar.gz|*.tgz)    tar ${tarq[@]+"${tarq[@]}"} -xzf "$archive" -C "$tmp" ;;
    *.tar)             tar ${tarq[@]+"${tarq[@]}"} -xf  "$archive" -C "$tmp" ;;
    *)                 die "unknown archive type: $archive" ;;
  esac
  top="$(find "$tmp" -mindepth 1 -maxdepth 1 -type d ! -name __MACOSX | head -n1)"
  [[ -n "$top" ]] || die "archive $archive looks empty"
  rm -rf "$dest"
  mv "$top" "$dest"
  rm -rf "$tmp"
}

# Unpack a package unless it is already there (or --force).
prepare_src() {
  local glob="$1" url="$2" dest="$3"
  if [[ -d "$dest" && $FORCE -eq 0 ]]; then
    info "source already unpacked: $dest"
    return
  fi
  extract_to "$(find_or_download "$glob" "$url")" "$dest"
}

#---------------------------- parse args ----------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --branch)     BRANCH="$2"; shift 2 ;;
    --prefix)     PREFIX="$2"; shift 2 ;;
    --clone-dir)  CLONE_DIR="$2"; shift 2 ;;
    --tarballs)   TARBALL_DIR="$2"; shift 2 ;;
    --jobs|-j)    JOBS="$2"; shift 2 ;;
    --orderings)  ORDERINGS="$2"; shift 2 ;;
    --modules)    MODULES="$2"; shift 2 ;;
    --skip-libs)  SKIP_LIBS=1; shift ;;
    --skip-pnm|--skip-karst) SKIP_PNM=1; shift ;;
    --force)      FORCE=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            usage; die "unknown option: $1" ;;
  esac
done

mkdir -p "$PREFIX"
PREFIX="$(cd "$PREFIX" && pwd)"
LIBROOT="$PREFIX/Libraries"
LIBDIR="$LIBROOT/lib"            # libblas.a and liblapack.a
LOGDIR="$PREFIX/logs"
DL_DIR="$PREFIX/downloads"
mkdir -p "$LIBROOT" "$LIBDIR" "$LOGDIR" "$DL_DIR"

BLAS_SRC="$LIBROOT/BLAS-3.12.0"
LAPACK_SRC="$LIBROOT/lapack-3.12.0"
METIS_SRC="$LIBROOT/metis-5.1.0"
METIS_DIR="$METIS_SRC/install"
SCOTCH_DIR="$LIBROOT/scotch_6.0.8"
MUMPS_DIR="$LIBROOT/MUMPS_5.6.0"

#---------------------------- choose branch -------------------------------
if [[ $SKIP_PNM -eq 0 && -z "$BRANCH" ]]; then
  if [[ -t 0 ]]; then
    echo "Which branch of the PNM code do you want to install?"
    PS3="Enter 1-${#BRANCH_CHOICES[@]}: "
    select b in "${BRANCH_CHOICES[@]}"; do
      [[ -n "${b:-}" ]] && { BRANCH="$b"; break; }
      echo "Please enter a number from the list."
    done
  else
    BRANCH="main"
    warn "no --branch given and not interactive: using 'main'"
  fi
fi
if [[ -n "$BRANCH" ]] && ! printf '%s\n' "${BRANCH_CHOICES[@]}" | grep -qx "$BRANCH"; then
  warn "branch '$BRANCH' is not one of: ${BRANCH_CHOICES[*]} (trying it anyway)"
fi
if [[ -z "$CLONE_DIR" ]]; then
  CLONE_DIR="$PREFIX/$(basename "$REPO_URL")"
  [[ "$BRANCH" != "main" ]] && CLONE_DIR="${CLONE_DIR}_${BRANCH}"
fi

#---------------------------- environment ---------------------------------
log "Checking build environment"
if [[ -n "$MODULES" ]]; then
  type module >/dev/null 2>&1 || die "--modules given but the 'module' command is not available"
  # shellcheck disable=SC2086
  module load $MODULES
fi
OS="$(uname -s)"
need "$CC"  "Load a compiler module, e.g. --modules gcc"
need "$CXX" "Load a compiler module, e.g. --modules gcc"
need "$FC"  "Load a compiler module, e.g. --modules gcc"
need make "";  need ar "";  need git ""
[[ $SKIP_LIBS -eq 0 ]] && { need flex "(needed by SCOTCH)"; need bison "(needed by SCOTCH)"; }
if [[ $SKIP_LIBS -eq 0 ]] && ! command -v cmake >/dev/null 2>&1; then
  if type module >/dev/null 2>&1; then
    info "cmake not found, trying 'module load cmake'"
    module load cmake || true
  fi
  need cmake "(needed by METIS) Try: module load cmake"
fi

FC_MAJOR="$("$FC" -dumpversion | cut -d. -f1)"
info "OS: $OS    CC: $(command -v "$CC")    FC: $FC (major version $FC_MAJOR)"
info "prefix:    $PREFIX"
[[ $SKIP_PNM -eq 0 ]] && info "PNM code:  $CLONE_DIR  (branch $BRANCH)"

# Where libgfortran lives (needed when linking the PNM code with g++).
FORTRAN_LIBDIR=""
for ext in so a dylib; do
  p="$("$FC" -print-file-name=libgfortran.$ext)"
  [[ "$p" == /* ]] && { FORTRAN_LIBDIR="$(dirname "$p")"; break; }
done
FORTRAN_LIBS="-lgfortran"
p="$("$FC" -print-file-name=libquadmath.a)"; [[ "$p" == /* ]] && FORTRAN_LIBS+=" -lquadmath"
if [[ "$OS" == "Linux" ]]; then SYS_LIBS="-lz -lm -lpthread -lrt"; else SYS_LIBS="-lz -lm -lpthread"; fi

# gfortran >= 10 treats MPI-style argument mismatches as errors.
FC_COMPAT=""
[[ "$FC_MAJOR" -ge 10 ]] && FC_COMPAT="-fallow-argument-mismatch"

#==========================================================================
if [[ $SKIP_LIBS -eq 0 ]]; then
#==========================================================================

#---------------------------- 1. BLAS -------------------------------------
log "1/5  BLAS 3.12.0"
if [[ -f "$LIBDIR/libblas.a" && $FORCE -eq 0 ]]; then
  info "already built: $LIBDIR/libblas.a"
else
  prepare_src "$BLAS_GLOB" "$BLAS_URL" "$BLAS_SRC"
  rm -f "$BLAS_SRC"/*.o "$BLAS_SRC"/*.a           # drop any prebuilt objects
  run_logged "$LOGDIR/blas.log" \
    make -C "$BLAS_SRC" -j "$JOBS" FC="$FC" FFLAGS="-O2 -frecursive" BLASLIB=libblas.a
  cp "$BLAS_SRC/libblas.a" "$LIBDIR/"
fi

#---------------------------- 2. LAPACK -----------------------------------
log "2/5  LAPACK 3.12.0"
if [[ -f "$LIBDIR/liblapack.a" && $FORCE -eq 0 ]]; then
  info "already built: $LIBDIR/liblapack.a"
else
  prepare_src "$LAPACK_GLOB" "$LAPACK_URL" "$LAPACK_SRC"
  sed -e "s|^CC *=.*|CC = $CC|" -e "s|^FC *=.*|FC = $FC|" \
      "$LAPACK_SRC/make.inc.example" > "$LAPACK_SRC/make.inc"
  make -C "$LAPACK_SRC" cleanlib >/dev/null 2>&1 || true
  info "this one takes a few minutes..."
  run_logged "$LOGDIR/lapack.log" make -C "$LAPACK_SRC" -j "$JOBS" lapacklib
  cp "$LAPACK_SRC/liblapack.a" "$LIBDIR/"
fi

#---------------------------- 3. METIS ------------------------------------
log "3/5  METIS 5.1.0"
if [[ -f "$METIS_DIR/lib/libmetis.a" && $FORCE -eq 0 ]]; then
  info "already built: $METIS_DIR/lib/libmetis.a"
else
  prepare_src "$METIS_GLOB" "$METIS_URL" "$METIS_SRC"
  # METIS 5.1.0 asks for an ancient CMake; newer CMake (>= 4) needs this.
  export CMAKE_POLICY_VERSION_MINIMUM=3.5
  (
    cd "$METIS_SRC"
    run_logged "$LOGDIR/metis.log" bash -c "
      make distclean >/dev/null 2>&1 || true
      make config prefix='$METIS_DIR' cc='$CC' &&
      make -j '$JOBS' && make install"
  )
  [[ -f "$METIS_DIR/lib/libmetis.a" ]] || die "METIS did not produce libmetis.a (see $LOGDIR/metis.log)"
fi

#---------------------------- 4. SCOTCH -----------------------------------
log "4/5  SCOTCH 6.0.8 (sequential + esmumps)"
if [[ -f "$SCOTCH_DIR/lib/libesmumps.a" && $FORCE -eq 0 ]]; then
  info "already built: $SCOTCH_DIR/lib/libesmumps.a"
else
  prepare_src "$SCOTCH_GLOB" "$SCOTCH_URL" "$SCOTCH_DIR"
  SCOTCH_CFLAGS="-O3 -fPIC -fcommon -DCOMMON_FILE_COMPRESS_GZ -DCOMMON_PTHREAD -DCOMMON_RANDOM_FIXED_SEED -DSCOTCH_RENAME -DSCOTCH_PTHREAD -Drestrict=__restrict -DIDXSIZE64"
  SCOTCH_LDFLAGS="-lz -lm -pthread"
  if [[ "$OS" == "Linux" ]]; then
    SCOTCH_LDFLAGS+=" -lrt"
  else
    SCOTCH_CFLAGS+=" -DCOMMON_PTHREAD_BARRIER -DCOMMON_TIMING_OLD"
  fi
  cat > "$SCOTCH_DIR/src/Makefile.inc" <<EOF
# Written by install_pnm_msi.sh
EXE		=
LIB		= .a
OBJ		= .o
MAKE		= make
AR		= ar
ARFLAGS		= -ruv
CAT		= cat
CCS		= $CC
CCP		= mpicc
CCD		= $CC
CFLAGS		= $SCOTCH_CFLAGS
CLIBFLAGS	=
LDFLAGS		= $SCOTCH_LDFLAGS
CP		= cp
LEX		= flex -Pscotchyy -olex.yy.c
LN		= ln
MKDIR		= mkdir -p
MV		= mv
RANLIB		= ranlib
YACC		= bison -pscotchyy -y -b y
EOF
  make -C "$SCOTCH_DIR/src" realclean >/dev/null 2>&1 || true
  # SCOTCH's own Makefiles are not -j safe.
  run_logged "$LOGDIR/scotch.log" make -C "$SCOTCH_DIR/src" scotch esmumps
  [[ -f "$SCOTCH_DIR/lib/libesmumps.a" ]] || die "SCOTCH did not produce libesmumps.a (see $LOGDIR/scotch.log)"
fi

#---------------------------- 5. MUMPS ------------------------------------
log "5/5  MUMPS 5.6.0 (sequential, double precision)"
if [[ -f "$MUMPS_DIR/lib/libdmumps.a" && $FORCE -eq 0 ]]; then
  info "already built: $MUMPS_DIR/lib/libdmumps.a"
else
  prepare_src "$MUMPS_GLOB" "$MUMPS_URL" "$MUMPS_DIR"

  ORD_FLAGS=""
  for o in $ORDERINGS; do
    case "$o" in pord|metis|scotch) ORD_FLAGS+=" -D$o" ;; *) die "unknown ordering '$o'";; esac
  done
  [[ "$ORD_FLAGS" == *-Dpord* ]] || ORD_FLAGS=" -Dpord$ORD_FLAGS"   # PORD is always built

  cat > "$MUMPS_DIR/Makefile.inc" <<EOF
#  Makefile.inc for MUMPS 5.6.0 -- written by install_pnm_msi.sh
#  Sequential (no MPI / ScaLAPACK) build, based on Make.inc/Makefile.inc.generic.SEQ

#---- orderings
SCOTCHDIR  = $SCOTCH_DIR
ISCOTCH    = -I\$(SCOTCHDIR)/include
LSCOTCH    = -L\$(SCOTCHDIR)/lib -lesmumps -lscotch -lscotcherr

LPORDDIR   = \$(topdir)/PORD/lib/
IPORD      = -I\$(topdir)/PORD/include/
LPORD      = -L\$(LPORDDIR) -lpord

METISDIR   = $METIS_DIR
IMETIS     = -I\$(METISDIR)/include
LMETIS     = -L\$(METISDIR)/lib -lmetis

ORDERINGSF = $ORD_FLAGS
ORDERINGSC = \$(ORDERINGSF)

LORDERINGS  = \$(LMETIS) \$(LPORD) \$(LSCOTCH)
IORDERINGSF = \$(ISCOTCH)
IORDERINGSC = \$(IMETIS) \$(IPORD) \$(ISCOTCH)

#---- compilers and tools
PLAT    =
LIBEXT  = .a
LIBEXT_SHARED = .so
SONAME  = -soname
FPIC_OPT = -fPIC
OUTC    = -o
OUTF    = -o
RM      = /bin/rm -f
CC      = $CC
FC      = $FC
FL      = $FC
EMPTY   =
AR      = ar vr \$(EMPTY)   # MUMPS needs the trailing space
RANLIB  = ranlib

#---- linear algebra
LAPACK  = -L$LIBDIR -llapack
LIBBLAS = -L$LIBDIR -lblas
LIBOTHERS = $SYS_LIBS

INCSEQ  = -I\$(topdir)/libseq
LIBSEQ  = \$(LAPACK) -L\$(topdir)/libseq -lmpiseq

# gfortran appends one underscore to symbol names
CDEFS   = -DAdd_

OPTF    = -O $FC_COMPAT
OPTC    = -O -I.
OPTL    = -O

INCS = \$(INCSEQ)
LIBS = \$(LIBSEQ)
LIBSEQNEEDED = libseqneeded
EOF
  make -C "$MUMPS_DIR" clean >/dev/null 2>&1 || true
  info "orderings: $ORD_FLAGS"
  info "this one takes several minutes..."
  if ! make -C "$MUMPS_DIR" -j "$JOBS" d >"$LOGDIR/mumps.log" 2>&1; then
    info "parallel build failed, retrying serially"
    run_logged "$LOGDIR/mumps.log" make -C "$MUMPS_DIR" d
  fi
  [[ -f "$MUMPS_DIR/lib/libdmumps.a" ]] || die "MUMPS did not produce libdmumps.a (see $LOGDIR/mumps.log)"

  # Quick self-test with the example that ships with MUMPS.
  info "testing MUMPS with examples/dsimpletest"
  run_logged "$LOGDIR/mumps_test.log" make -C "$MUMPS_DIR/examples" d
  if (cd "$MUMPS_DIR/examples" && ./dsimpletest < input_simpletest_real) >>"$LOGDIR/mumps_test.log" 2>&1 \
     && grep -q "Solution is" "$LOGDIR/mumps_test.log"; then
    info "MUMPS test passed: $(grep -A1 'Solution is' "$LOGDIR/mumps_test.log" | tr -s ' \n' ' ')"
  else
    warn "MUMPS self-test did not run cleanly, see $LOGDIR/mumps_test.log"
  fi
fi

fi  # SKIP_LIBS

#==========================================================================
#  PNM code
#==========================================================================
if [[ $SKIP_PNM -eq 0 ]]; then
  for f in "$LIBDIR/libblas.a" "$LIBDIR/liblapack.a" "$METIS_DIR/lib/libmetis.a" \
           "$SCOTCH_DIR/lib/libesmumps.a" "$MUMPS_DIR/lib/libdmumps.a"; do
    [[ -f "$f" ]] || die "missing $f -- build the libraries first (run without --skip-libs)"
  done

  log "Cloning PNM code (branch: $BRANCH)"
  if [[ -d "$CLONE_DIR/.git" ]]; then
    info "already cloned: $CLONE_DIR"
    cur="$(git -C "$CLONE_DIR" rev-parse --abbrev-ref HEAD)"
    [[ "$cur" == "$BRANCH" ]] || warn "existing clone is on branch '$cur', not '$BRANCH' (left as is)"
  else
    git clone --branch "$BRANCH" "$REPO_URL" "$CLONE_DIR" \
      || die "git clone failed (check network / branch name '$BRANCH')"
  fi

  # Makefile templates: use the repo's own, else the copies shipped with this script.
  for t in make.inc.template algorithms/Makefile.template src/Makefile.template; do
    if [[ ! -f "$CLONE_DIR/$t" ]]; then
      [[ -f "$TEMPLATE_DIR/$t" ]] || die "$t is not in the repo and not in $TEMPLATE_DIR"
      info "repo has no $t, using $TEMPLATE_DIR/$t"
      cp "$TEMPLATE_DIR/$t" "$CLONE_DIR/$t"
    fi
  done

  log "Writing $CLONE_DIR/make.inc"
  sed -e "s|^LIBROOT *=.*|LIBROOT    = $LIBROOT|" \
      -e "s|^CC  *=.*|CC  = $CC|" \
      -e "s|^CXX *=.*|CXX = $CXX|" \
      -e "s|^FC  *=.*|FC  = $FC|" \
      -e "s|^FORTRAN_LIBDIR *=.*|FORTRAN_LIBDIR = $FORTRAN_LIBDIR|" \
      -e "s|^FORTRAN_LIBS *=.*|FORTRAN_LIBS   = $FORTRAN_LIBS|" \
      -e "s|^SYS_LIBS *=.*|SYS_LIBS       = $SYS_LIBS|" \
      "$CLONE_DIR/make.inc.template" > "$CLONE_DIR/make.inc"
  grep -E '^(LIBROOT|CC|CXX|FC|FORTRAN_LIBDIR|SYS_LIBS) ' "$CLONE_DIR/make.inc" | sed 's/^/    /'

  log "Building the PNM code (bin/karst)"
  [[ $FORCE -eq 1 ]] && make -C "$CLONE_DIR/src" -f Makefile.template clean >/dev/null 2>&1 || true
  run_logged "$LOGDIR/pnm_build.log" make -C "$CLONE_DIR/src" -f Makefile.template -j "$JOBS"
  [[ -x "$CLONE_DIR/bin/karst" ]] || die "PNM executable bin/karst was not produced (see $LOGDIR/pnm_build.log)"

  log "Done"
  info "executable : $CLONE_DIR/bin/karst"
  info "libraries  : $LIBROOT"
  info "rebuild after editing the code:"
  info "    cd $CLONE_DIR/src && make -f Makefile.template -j $JOBS"
else
  log "Done (libraries only): $LIBROOT"
fi
