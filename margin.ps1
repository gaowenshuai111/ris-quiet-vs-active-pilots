foreach($a in 6,3,2){
gcc -O3 -mavx2 -ffp-contract=off -DDISABLE_COUNTERS "-DMEM=$a" -shared runner.c -o u$a.dll
if($LASTEXITCODE){exit 1}
}
python margin.py 1
