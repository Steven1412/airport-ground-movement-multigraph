#!/bin/bash
# Reproduce the remaining results of the paper (everything except computation times), after reproduce/run_main.sh:
#   w11     the 11-weight comparison: all main-table methods at lambda = 0, 0.1, ..., 1 (reuses run_main.sh stages)
#   abl     ablation (Table ablation a) and random nomination / random swaps (Table ablation b)
#   ofair   ordering layer against random swaps under equal stopping rule and equal number of evaluations
#   tl      transfer learning: networks of the UP and DN chains at all 11 weights (BI is assembled from them)
#   curve   learning curves at lambda = 0.5 (checkpoints evaluated on the validation period)
#   bsz     batch sizes 5, 10, 15, 20 at lambda = 0.5
#   tables  all table scripts -> runs/repro_TABLE_*.txt
#   all     everything above in this order
# Usage as for run_main.sh (PY, PAR, DEV, FAST_SELECT; finished outputs are skipped on a re-run):
#   setsid nohup bash reproduce/run_tables.sh all > runs/repro_tables.log 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
[ -f data/heur_hkg.csv ] || { echo "run from the repository root (data/heur_hkg.csv not found)"; exit 1; }
export PYTHONIOENCODING=utf-8 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
M=scripts/pipeline
export PY="${PY:-python}" PAR="${PAR:-16}" DEV="${DEV:-cpu}" FAST_SELECT="${FAST_SELECT:-1}"
STAGE="${1:-all}"
W3="0 500 1000"; W11="0 100 200 300 400 500 600 700 800 900 1000"
CELLS=""; for B in 2884 3000 3200 3400; do for F in 0.8 1 1.3; do CELLS="$CELLS ${B}_${F}"; done; done
NB=""; P=""
if [ "${SMOKE:-0}" = 1 ]; then W3="500"; W11="300 500"; CELLS="3000_1"; NB="--n_batches 1"; P=smoke_; fi   # SMOKE=1: any stage at smoke size
CL=$(echo $CELLS | tr ' ' ',')
LOG=runs/repro_logs; mkdir -p $LOG
OF=runs/${P}fgrt_full_ord; AB=runs/${P}exp2_abl; FX=runs/${P}ofair; TL=runs/exp2_tl; TLO=runs/${P}exp2_tl; BZ2=runs/${P}exp2_bsz; BZT=runs/${P}exp3_bsz_tm
MODI=runs/fgrt_full_models; NM=runs/nompref_models; SWAP=$(cat runs/swappref/chosen.txt)
mkdir -p $AB $FX $TLO/ord $TLO/curve_eval $BZ2 $BZT

tg()  { printf 'w%03d' "$1"; }
pr()  { awk -v t="$1" 'BEGIN{printf "%g,%g", t / 1000.0, 1.0 - t / 1000.0}'; }
sc()  { if [ "$1" = "3000" ]; then echo "runs/dsp_$2/scenario.json"; else echo "runs/tsp_$1_$2/scenario.json"; fi; }
throttle() { while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do sleep 5; done; }
thr() { $PY -c "import torch;d=torch.load('$1',map_location='cpu',weights_only=False)['thr'];print(d.get(20, d.get('20')))"; }
NOMF() { local f=$NM/nom_blind_$(tg $1).pth; echo "nom:$f:$(thr $f)"; }
OSB() {   # OSB <model> <lambda x 1000> <scenario> <output> <extra args...>   (our pipeline, as published)
  local mod=$1 v=$2 s=$3 out=$4; shift 4
  $PY -u $M/order_search_batch.py --model $mod --mc 2 --preference $(pr $v) --scenario "$s" \
    --swapk 1 --swap_model $SWAP --inc --full_graph "$@" $NB --out $out < /dev/null
}
DPP() {   # DPP <source> <lambda x 1000> <scenario> <u> <output>
  local src=$1 v=$2 s=$3 m=$4 out=$5
  $PY -u $M/dp_post.py --src $src --scenario "$s" --mc $m --fast --pref $(pr $v) $NB --out $out < /dev/null
}

stage_w11() {
  for s in ours marl refs stgt; do WS="$W11" bash reproduce/run_main.sh $s; done   # SMOKE is passed through
}

stage_abl() {    # IL+N, IL+O, IL with DP; random nomination (RNrO) and random swaps (RNOr)
  local v T c S NOM
  for v in $W3; do T=$(tg $v); NOM=$(NOMF $v)
    for c in $CELLS; do S="$(sc ${c%_*} ${c#*_})"
      ( O=$AB/RN_${T}_$c.json; [ -s $O ] || OSB $MODI/ind_$T.pth $v "$S" $O --best_of 8 --bo_flag $NOM --swap_rounds 0 > $LOG/abl_RN_${T}_$c.log 2>&1
        for m in 2 10 0; do D=$AB/RN_${T}_dp${m}_$c.json; [ -s $D ] || [ ! -s $O ] || DPP $O $v "$S" $m $D > $LOG/abl_RN_dp${m}_${T}_$c.log 2>&1; done ) &
      throttle $PAR
      ( O=$AB/RO_${T}_$c.json; [ -s $O ] || OSB $MODI/ind_$T.pth $v "$S" $O --best_of 0 --swap_rounds 8 > $LOG/abl_RO_${T}_$c.log 2>&1
        for m in 2 10 0; do D=$AB/RO_${T}_dp${m}_$c.json; [ -s $D ] || [ ! -s $O ] || DPP $O $v "$S" $m $D > $LOG/abl_RO_dp${m}_${T}_$c.log 2>&1; done ) &
      throttle $PAR
      ( for m in 2 10 0; do D=$AB/R_${T}_dp${m}_$c.json; [ -s $D ] || [ ! -s $OF/R3_${T}_$c.json ] || DPP $OF/R3_${T}_$c.json $v "$S" $m $D > $LOG/abl_R_dp${m}_${T}_$c.log 2>&1; done ) &
      throttle $PAR
      ( O=$AB/RNrO_${T}_$c.json; [ -s $O ] || OSB $MODI/ind_$T.pth $v "$S" $O --best_of 8 --bo_flag rand:0.2:1 --swap_rounds 8 > $LOG/abl_RNrO_${T}_$c.log 2>&1 ) &
      throttle $PAR
      ( O=$AB/RNOr_${T}_$c.json; [ -s $O ] || OSB $MODI/ind_$T.pth $v "$S" $O --best_of 8 --bo_flag $NOM --swap_rounds 8 --swap_rand 1 > $LOG/abl_RNOr_${T}_$c.log 2>&1 ) &
      throttle $PAR
    done
  done
  wait
}

stage_ofair() {  # needs stage abl (Rc1 = exp2_abl/RNOr)
  local v T c S NOM MOD k
  for v in $W3; do T=$(tg $v); NOM=$(NOMF $v); MOD=$MODI/ind_$T.pth
    for c in $CELLS; do S="$(sc ${c%_*} ${c#*_})"
      for k in 1 2 3; do
        ( O=$FX/Rs${k}_${T}_$c.json; [ -s $O ] || OSB $MOD $v "$S" $O --best_of 8 --bo_flag $NOM --swap_rounds 8 --swap_rand $k --swap_rand_stop > $LOG/of_Rs${k}_${T}_$c.log 2>&1
          D=$FX/Rs${k}_${T}_dp10_$c.json; [ -s $D ] || [ ! -s $O ] || DPP $O $v "$S" 10 $D > $LOG/of_Rs${k}_dp10_${T}_$c.log 2>&1 ) &
        throttle $PAR
      done
      for k in 2 3; do
        ( O=$FX/Rc${k}_${T}_$c.json; [ -s $O ] || OSB $MOD $v "$S" $O --best_of 8 --bo_flag $NOM --swap_rounds 8 --swap_rand $k > $LOG/of_Rc${k}_${T}_$c.log 2>&1
          D=$FX/Rc${k}_${T}_dp10_$c.json; [ -s $D ] || [ ! -s $O ] || DPP $O $v "$S" 10 $D > $LOG/of_Rc${k}_dp10_${T}_$c.log 2>&1 ) &
        throttle $PAR
      done
      ( D=$FX/Rc1_${T}_dp10_$c.json; [ -s $D ] || [ ! -s $AB/RNOr_${T}_$c.json ] || DPP $AB/RNOr_${T}_$c.json $v "$S" 10 $D > $LOG/of_Rc1_dp10_${T}_$c.log 2>&1 ) &
      throttle $PAR
      ( O=$FX/Lc_${T}_$c.json; [ -s $O ] || OSB $MOD $v "$S" $O --best_of 8 --bo_flag $NOM --swap_rounds 8 --swap_cont > $LOG/of_Lc_${T}_$c.log 2>&1
        D=$FX/Lc_${T}_dp10_$c.json; [ -s $D ] || [ ! -s $O ] || DPP $O $v "$S" 10 $D > $LOG/of_Lc_dp10_${T}_$c.log 2>&1 ) &
      throttle $PAR
      ( O=$FX/Ld_${T}_$c.json; [ -s $O ] || OSB $MOD $v "$S" $O --best_of 8 --bo_flag $NOM --swap_rounds 8 > $LOG/of_Ld_${T}_$c.log 2>&1 ) &
      throttle $PAR
    done
  done
  wait
}

stage_tl() {     # UP chain: lambda = 0.1 ... 1 (start = IND at 0); DN chain: 0 ... 0.9 (start = IND at 1)
  local ch v T c S O NOM mod
  for ch in up dn; do
    for v in $W11; do T=$(tg $v)
      { [ $ch = up ] && [ $v = 0 ]; } && continue
      { [ $ch = dn ] && [ $v = 1000 ]; } && continue
      mod=$TL/models/${ch}_$T.pth; NOM=$(NOMF $v)
      for c in $CELLS; do S="$(sc ${c%_*} ${c#*_})"
        ( O=$TLO/ord/R3cNS_${ch}_${T}_$c.json
          [ -s $O ] || OSB $mod $v "$S" $O --best_of 8 --bo_flag $NOM --swap_rounds 8 > $LOG/tl_${ch}_${T}_$c.log 2>&1
          for m in 2 10; do D=$TLO/ord/R3cNS_${ch}_${T}_dp${m}_$c.json; [ -s $D ] || [ ! -s $O ] || DPP $O $v "$S" $m $D > $LOG/tl_${ch}_${T}_dp${m}_$c.log 2>&1; done ) &
        throttle $PAR
      done
    done
  done
  wait
}

stage_curve() {  # checkpoints of the three training runs at lambda = 0.5, evaluated on the validation period
  local arm ck o
  for arm in scratch up dn; do
    mkdir -p $TLO/curve_eval/$arm
    for ck in $TL/curve/$arm/ck_*.pth; do
      o=$TLO/curve_eval/$arm/$(basename ${ck%.pth}).json
      [ -s $o ] || OSB $ck 500 runs/vsp_2400_1/scenario.json $o --best_of 0 --swap_rounds 0 > /dev/null 2>&1 &
      throttle $PAR
    done
  done
  wait
}

stage_bsz() {    # batch sizes at lambda = 0.5 (B = 10 uses the original scenarios)
  local n c S2 NOM5 O D; NOM5=$(NOMF 500)
  for n in 5 10 15 20; do
    for c in $CELLS; do
      if [ $n = 10 ]; then S2="$(sc ${c%_*} ${c#*_})"; else
        S2=$BZ2/sc_n${n}_$c/scenario.json
        [ -s $S2 ] || $PY -u $M/rebatch.py --scenario "$(sc ${c%_*} ${c#*_})" --size $n --out $S2 > /dev/null
      fi
      ( O=$BZT/R3cNS_n${n}_$c.json
        [ -s $O ] || OSB $MODI/ind_w500.pth 500 $S2 $O --best_of 8 --bo_flag $NOM5 --swap_rounds 8 --batch_times > $LOG/bsz_n${n}_$c.log 2>&1
        D=$BZT/R3cNS_n${n}_dp10_$c.json; [ -s $D ] || [ ! -s $O ] || DPP $O 500 $S2 10 $D > $LOG/bsz_dp10_n${n}_$c.log 2>&1 ) &
      throttle $PAR
    done
  done
  wait
}

stage_tables() {
  local F='Warning\|warnings.warn\|hypotest_fun_out'
  run_t() { local nm=$1; shift; $PY -u "$@" 2>&1 | grep -v "$F" > runs/${P}repro_TABLE_$nm.txt; echo "  table $nm: $(wc -l < runs/${P}repro_TABLE_$nm.txt) lines"; }
  run_t main     $M/t3_table.py --prefix "$P" --cells $CL --ws3 0,500,1000
  run_t exp2     $M/exp2_table.py --prefix "$P" --parts A,B,C,D --cells $CL --ws3 0,500,1000 --ws11 $(echo $W11 | tr ' ' ',') --curve_w 500 --bsz_w 500 --sizes 5,10,15,20
  run_t ofair    $M/ofair_table.py --prefix "$P" --cells $CL --ws3 0,500,1000
  run_t meet     $M/meet_table.py --prefix "$P" --cells $CL
  run_t wang5    $M/wang5_table.py --prefix "$P" --ws $(echo $W11 | tr ' ' ',') --cells $CL
  run_t lamdecomp $M/lam_decomp.py --prefix "$P" --ws $(echo $W11 | tr ' ' ',') --cells $CL
  run_t acct     $M/acct_table.py --prefix "$P" --cells $CL --ws3 0,500,1000 --ws11 $(echo $W11 | tr ' ' ',')
  run_t bsz      $M/bsz_table.py --prefix "$P" --cells $CL --w 500 --sizes 5,10,15,20
  run_t fronts   $M/front_table.py --prefix "$P" --cells $CL --ws $(echo $W11 | tr ' ' ',')
  run_t lam1     $M/lam1_quant.py --prefix "$P" --cells $CL --ws 0,500,1000
  run_t profiles $M/prof_table.py --prefix "$P" --cells $CL
}

echo "== $STAGE  $(date '+%F %T')  PAR=$PAR FAST_SELECT=$FAST_SELECT DEV=$DEV"
case $STAGE in
  w11) stage_w11 ;; abl) stage_abl ;; ofair) stage_ofair ;; tl) stage_tl ;; curve) stage_curve ;; bsz) stage_bsz ;;
  tables) stage_tables ;;
  all) stage_abl; stage_ofair; stage_tl; stage_curve; stage_bsz; stage_w11; stage_tables ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
echo "== done $STAGE  $(date '+%F %T')"
