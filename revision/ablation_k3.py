"""Runs the attention ablation for the top 1, 3, 5 and 10 patches."""
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), 'revision'))
import attention_ablation as A
A.TOPK = [1, 3, 5, 10]; A.FRACS = []
sys.exit(A.main(['--runs', 'foundation_models/hoptimus0_multiseed/seed_*', '--gpu', '-1']))
