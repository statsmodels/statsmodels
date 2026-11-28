#!/usr/bin/env bash

CMD="python -m pip install numpy"

echo "Python location: $(where python)"
python -m pip install --upgrade pip setuptools wheel build
python -m pip install -r requirements-dev.txt

python -m pip uninstall numpy scipy pandas cython -y

if [[ -n ${NUMPY_VERSION} ]]; then CMD="$CMD==${NUMPY_VERSION}"; fi;
CMD="$CMD scipy"
if [[ -n ${SCIPY_VERSION} ]]; then CMD="$CMD==${SCIPY_VERSION}"; fi;
CMD="$CMD pandas"
if [[ -n ${PANDAS_VERSION} ]]; then CMD="$CMD==${PANDAS_VERSION}"; fi;
CMD="$CMD cython"
if [[ -n ${CYTHON_VERSION} ]]; then CMD="$CMD==${CYTHON_VERSION}"; fi;

if [[ ${USE_MATPLOTLIB} == true ]]; then
  CMD="$CMD matplotlib"
  if [[ -n ${MATPLOTLIB_VERSION} ]]; then
    CMD="$CMD==${MATPLOTLIB_VERSION}";
  fi
else
  # Uninstall if not needed
  python -m pip uninstall matplotlib -y || true
fi

CMD="${CMD} patsy"
if [[ -n ${PATSY_VERSION} ]]; then CMD="$CMD==${PATSY_VERSION}"; fi;
if [[ -n ${FORMULAIC_VERSION} ]]; then CMD="$CMD formulaic==${FORMULAIC_VERSION}"; fi;
echo $CMD
eval $CMD || exit 1

if [[ ${USE_CVXOPT} = true ]]; then python -m pip install cvxopt; fi

if [ "${PIP_PRE}" = true ]; then
  python -m pip install -i https://pypi.anaconda.org/scientific-python-nightly-wheels/simple numpy pandas scipy --upgrade --use-deprecated=legacy-resolver
  if [[ ${USE_MATPLOTLIB} == true ]]; then
    python -m pip install -i https://pypi.anaconda.org/scientific-python-nightly-wheels/simple matplotlib --upgrade --use-deprecated=legacy-resolver
  fi
fi
