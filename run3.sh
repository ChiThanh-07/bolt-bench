for m in one_way bundle_one_way free_180; do PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python arms2.py $1 $m 0 0 0 cont,final,skel,plain 10:30,11:30; done
