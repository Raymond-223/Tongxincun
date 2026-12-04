import argparse
import json
import hashlib
from pathlib import Path
from src.evaluation import evaluate
from src.reporting import outputs

def main():
    parser=argparse.ArgumentParser(description='同心存固定制度经营仿真及交付材料一键生成')
    parser.add_argument('--config',default='config/parameters.json')
    parser.add_argument('--reuse-evaluation',action='store_true',help='只在配置和模型未改变时使用已保存的蒙特卡洛结果')
    args=parser.parse_args();root=Path(__file__).resolve().parent
    cfg=json.loads((root/args.config).read_text(encoding='utf-8'))
    if cfg['months']<12:raise ValueError('稳定资金观察至少需要12个月')
    for folder in ['tables','figures','product','report']:(root/'results'/folder).mkdir(parents=True,exist_ok=True)
    (root/'data').mkdir(parents=True,exist_ok=True)
    frozen=json.loads((root/'config/frozen_components.json').read_text(encoding='utf-8'))
    for file,digest in frozen.items():
        if hashlib.sha256((root/file).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen component changed: '+file)
    scheme=json.loads((root/'config/fixed_scheme.json').read_text(encoding='utf-8'))
    if not args.reuse_evaluation:evaluate(cfg,scheme,root)
    print(json.dumps(outputs(cfg,scheme,root),ensure_ascii=False,indent=2))

if __name__=='__main__': main()
