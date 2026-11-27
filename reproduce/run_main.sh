#!/bin/bash
# Reproduce the main comparison (Tables 3 and 4: cost differences against NAMOA*-2, lambda = 0, 0.5, 1, 12 test cases).
#
#   bash reproduce/run_main.sh check      # environment and input files (seconds)
#   bash reproduce/run_main.sh smoke      # one test case, one batch, lambda = 0.5 (a few minutes)
#   bash reproduce/run_main.sh all        # everything below, resumable (re-running skips finished outputs)
#   bash reproduce/run_main.sh refs|stgt|ours|marl|table   # single stages
#
# Run long stages detached, e.g.  setsid nohup bash reproduce/run_main.sh all > runs/repro_main.log 2>&1 &
# Environment variables: PY (python executable), PAR (parallel jobs, default 16), DEV (cpu/cuda for MARL, default cpu),
#   FAST_SELECT (1 = equivalent O(n log n) label selection in NAMOA*, identical plans; 0 = original selection, much slower).
# The commands are those that produced the published results; outputs keep the original file names so that
# reproduce/make_tables.sh reads them unchanged.
set -u
cd "$(dirname "$0")/.." || exit 1
[ -f data/heur_hkg.csv ] || { echo "run from the repository root (data/heur_hkg.csv not found)"; exit 1; }
export PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
M=scripts/pipeline
PY="${PY:-python}"
PAR="${PAR:-16}"
DEV="${DEV:-cpu}"
FAST_SELECT="${FAST_SELECT:-1}"
STAGE="${1:-all}"
W3="${WS:-0 500 1000}"          # WS: other weights, e.g. WS="$(seq -s ' ' 0 100 1000)" for the 11-weight comparison
CELLS=""; for B in 2884 3000 3200 3400; do for F in 0.8 1 1.3; do CELLS="$CELLS ${B}_${F}"; done; done
NB=""; P=""      # P: output prefix (smoke runs never mix with full runs)
if [ "$STAGE" = "smoke" ] || [ "${SMOKE:-0}" = 1 ]; then W3="${WS:-500}"; CELLS="3000_1"; NB="--n_batches 1"; P=smoke_; fi   # SMOKE=1: any stage at smoke size
LOG=runs/repro_logs; mkdir -p $LOG runs/${P}fgrt_full_ord runs/${P}wang5_ndp

tg()   { printf 'w%03d' "$1"; }
pr()   { awk -v t="$1" 'BEGIN{printf "%g,%g", t / 1000.0, 1.0 - t / 1000.0}'; }
sc()   { if [ "$1" = "3000" ]; then echo "runs/dsp_$2/scenario.json"; else echo "runs/tsp_$1_$2/scenario.json"; fi; }
nanc() { awk -v t="$1" 'BEGIN{printf "%d", int(t / 250.0 + 0.5) * 250}'; }      # nearest STGT anchor weight
throttle() { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do sleep 5; done; }
M1="rolling_horizon_m1_dens.py --seconds --fix_adjust --fix_lock"
FS=""; [ "$FAST_SELECT" = 1 ] && FS="--fast_select"

stage_check() {
  local bad=0
  $PY -c "import torch, numpy, networkx, torch_geometric, scipy; print('python', __import__('sys').version.split()[0], 'torch', torch.__version__, 'numpy', numpy.__version__, 'networkx', networkx.__version__, 'pyg', torch_geometric.__version__)" \
    || { echo "missing packages (see requirements.txt)"; bad=1; }
  if [ -f MANIFEST.md5 ]; then
    md5sum -c --quiet MANIFEST.md5 && echo "all $(wc -l < MANIFEST.md5) files match MANIFEST.md5" || bad=1
  fi
  if [ -f DATA.md5 ]; then
    local miss; miss=$(awk '{print $2}' DATA.md5 | while read -r f; do [ -e "$f" ] || echo "$f"; done | wc -l)
    if [ "$miss" -gt 0 ]; then
      echo "$miss of $(wc -l < DATA.md5) data files are missing: the flight data are not public (see README, Data)"; bad=1
    else
      md5sum -c --quiet DATA.md5 && echo "all $(wc -l < DATA.md5) data files match DATA.md5" || bad=1
    fi
  fi
  [ "$bad" = 0 ] && echo "check passed" || { echo "check FAILED"; exit 1; }
}

stage_refs() {   # NAMOA*-2 (reference) and NAMOA*-1 on the full multigraph
  local v c T B F t
  for v in $W3; do T=$(tg $v)
    for c in $CELLS; do B=${c%_*}; F=${c#*_}
      for mc in 2 1; do
        [ $mc = 2 ] && t=${P}tlfg_${T}_$c || t=${P}fgm1_${T}_$c
        [ -f runs/$t/summary.json ] && continue
        $PY -u $M1 --mc $mc --full_graph $FS --pref $(pr $v) --scenario "$(sc $B $F)" --start_sample $B $NB --tag $t \
          < /dev/null 2>&1 | gzip -c > $LOG/$t.log.gz &
        throttle $PAR
      done
    done
  done
  wait
}

stage_stgt() {   # NAMOA*-STGT-2 and -STGT-1: search on the subgraph predicted by the STGT of the nearest anchor weight
  local v c T B F t A
  for v in $W3; do T=$(tg $v); A=$(tg $(nanc $v))
    for c in $CELLS; do B=${c%_*}; F=${c#*_}
      for mc in 2 1; do
        [ $mc = 2 ] && t=${P}tlm1_${T}_$c || t=${P}rdm1_${T}_$c
        [ -f runs/$t/summary.json ] && continue
        $PY -u $M1 --mc $mc $FS --stgt_tag $A --pref $(pr $v) --scenario "$(sc $B $F)" --start_sample $B $NB --tag $t \
          < /dev/null 2>&1 | gzip -c > $LOG/$t.log.gz &
        throttle $PAR
      done
    done
  done
  wait
}

stage_ours() {   # IL, IL+N+O, and the DP pass with u = 1, 2, 10 and all profiles
  local v c T S O MOD NM SWAP NOM THR
  O=runs/${P}fgrt_full_ord; MOD=runs/fgrt_full_models; NM=runs/nompref_models; SWAP=$(cat runs/swappref/chosen.txt)
  for v in $W3; do T=$(tg $v); NOM=$NM/nom_blind_$T.pth
    THR=$($PY -c "import torch;d=torch.load('$NOM',map_location='cpu',weights_only=False)['thr'];print(d.get(20, d.get('20')))")
    for c in $CELLS; do S="$(sc ${c%_*} ${c#*_})"
      ( [ -s $O/R3_${T}_$c.json ] || $PY -u $M/order_search_batch.py --model $MOD/ind_$T.pth --mc 2 --preference $(pr $v) \
          --scenario "$S" --swapk 1 --swap_model $SWAP --inc --full_graph --best_of 0 --swap_rounds 0 \
          --out $O/R3_${T}_$c.json $NB < /dev/null > $LOG/R3_${T}_$c.log 2>&1
        SRC=$O/R3cNS_${T}_$c.json
        [ -s $SRC ] || $PY -u $M/order_search_batch.py --model $MOD/ind_$T.pth --mc 2 --preference $(pr $v) \
          --scenario "$S" --swapk 1 --swap_model $SWAP --inc --full_graph --best_of 8 --bo_flag nom:$NOM:$THR --swap_rounds 8 \
          --out $SRC $NB < /dev/null > $LOG/R3cNS_${T}_$c.log 2>&1 || exit 1
        for m in 1 2 10 0; do
          if [ $m = 0 ]; then D=runs/${P}wang5_ndp/O_${T}_dp0_$c.json; else D=$O/R3cNS_${T}_dp${m}_$c.json; fi
          [ -s $D ] || $PY -u $M/dp_post.py --src $SRC --scenario "$S" --mc $m --fast --pref $(pr $v) $NB \
            --out $D < /dev/null > $LOG/dp${m}_${T}_$c.log 2>&1
        done ) &
      throttle $PAR
    done
  done
  wait
}

stage_marl() {   # MARL (re-implementation of Yang et al. 2026) and SP-Greedy
  local v c T S MODEL MO GO
  for v in $W3; do T=$(tg $v)
    if [ $v = 0 ] || [ $v = 1000 ]; then MODEL=runs/exp2_marl/seg_marl_$T.pth; MO=runs/${P}exp2_marl_$T; GO=runs/${P}exp2_greedy_$T
    else MODEL=runs/exp3_marl/seg_marl_$T.pth; MO=runs/${P}exp3_marl_$T; GO=runs/${P}exp3_greedy_$T; fi   # as published
    mkdir -p $MO $GO
    for c in $CELLS; do S="$(sc ${c%_*} ${c#*_})"
      [ -s $MO/$c.json ] || OMP_NUM_THREADS=2 $PY -u $M/marl_t8.py --model $MODEL --preference $(pr $v) --scenario "$S" \
        --device $DEV $NB --out $MO/$c.json < /dev/null > $LOG/marl_${T}_$c.log 2>&1 &
      [ -s $GO/$c.json ] || $PY -u $M/marl_t8.py --greedy --preference $(pr $v) --scenario "$S" $NB \
        --out $GO/$c.json < /dev/null > $LOG/greedy_${T}_$c.log 2>&1 &
      throttle $PAR
    done
  done
  wait
}

stage_table() {
  local cl; cl=$(echo $CELLS | tr ' ' ',')
  $PY -u $M/t3_table.py --prefix "$P" --cells "$cl" --ws3 "$(echo $W3 | tr ' ' ',')" > runs/${P}repro_TABLE_main.txt 2> runs/${P}repro_TABLE_main.err \
    && echo "table: runs/${P}repro_TABLE_main.txt" || { echo "table FAILED"; tail -5 runs/${P}repro_TABLE_main.err; }
}

echo "== $STAGE  $(date '+%F %T')  PAR=$PAR FAST_SELECT=$FAST_SELECT DEV=$DEV"
case $STAGE in
  check) stage_check ;;
  refs)  stage_refs ;;
  stgt)  stage_stgt ;;
  ours)  stage_ours ;;
  marl)  stage_marl ;;
  table) stage_table ;;
  smoke|all) stage_check; stage_ours; stage_marl; stage_refs; stage_stgt; stage_table ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
echo "== done $STAGE  $(date '+%F %T')"
