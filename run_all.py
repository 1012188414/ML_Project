"""Run every experiment of the report.

    python run_all.py                         # everything
    python run_all.py --stages two_stage      # one or more stages
    python run_all.py --smoke --no-pretrained # tiny end-to-end test on a few photos (writes to results_smoke/)

Stages
  check       data check (files, splits, folds, patient separation, contradictory records)
  cache       resize every photo once; pre-degrade the test photos (13 conditions)
  clinical    A1: clinical-only LR, random forest, XGBoost
  two_stage   image-only networks for B, C1, C2 -> cross-fitted logits -> two-stage LR fusion
              (image, image+all, add-one, drop-one; B also missing-only and 10 shuffles)
  end_to_end  end-to-end networks: <EXP>_image, <EXP>_clin, add-one, drop-one (B, C1, C2);
              B_missing_only; B_shuf + 9 repeats
  evaluate    test AP of every model and the report tables -> results/summary/

The run is resumable: finished networks, features and predictions are skipped, so after an interruption
start the same command again. The console output is also saved to results/logs/run_all.log.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
STAGES = ['check', 'cache', 'clinical', 'two_stage', 'end_to_end', 'evaluate']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--stages', nargs='+', choices=STAGES, default=STAGES)
    parser.add_argument('--backbones', nargs='+', default=None, help='Default: all five backbones.')
    parser.add_argument('--device', default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])
    parser.add_argument('--workers', type=int, default=4, help='DataLoader / cache worker processes.')
    parser.add_argument('--smoke', action='store_true', help='Tiny end-to-end test on a few photos.')
    parser.add_argument('--no-pretrained', action='store_true', help='Debug: random weights (no download).')
    parser.add_argument('--force', action='store_true', help='Redo finished steps instead of skipping them.')
    args = parser.parse_args()

    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    env.setdefault('PYTHONWARNINGS', 'ignore::FutureWarning')
    if args.smoke:
        env['DR_SMOKE'] = '1'
    if args.no_pretrained:
        env['DR_NO_PRETRAINED'] = '1'
    os.environ.update({k: env[k] for k in ('DR_SMOKE', 'DR_NO_PRETRAINED') if k in env})
    sys.path.insert(0, str(SRC))
    import common as C

    backbones = args.backbones or list(C.BACKBONES)
    unknown = set(backbones) - set(C.BACKBONES)
    if unknown:
        parser.error(f'Unknown backbones: {sorted(unknown)}')
    stages = [s for s in STAGES if s in args.stages]
    C.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(C.LOG_DIR / 'run_all.log', 'a', encoding='utf-8')
    started = time.perf_counter()

    def say(text):
        print(text, flush=True)
        log.write(text + '\n')
        log.flush()

    def run(script, *extra, device=False, workers=False, models=True):
        cmd = [sys.executable, str(SRC / script), *map(str, extra)]
        if models:
            cmd += ['--backbones', *backbones]
        if device:
            cmd += ['--device', args.device]
        if workers:
            cmd += ['--workers', str(args.workers)]
        if args.force and script != 'evaluate.py' and script != 'check_data.py':
            cmd.append('--force')
        say(f'\n$ {" ".join(cmd[1:])}')
        t0 = time.perf_counter()
        process = subprocess.Popen(cmd, cwd=SRC, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
        log.flush()
        if process.wait() != 0:
            say(f'FAILED ({script}, exit code {process.returncode}). Fix the problem and rerun the same command; '
                'finished steps will be skipped.')
            sys.exit(process.returncode)
        say(f'--- done in {time.perf_counter() - t0:.0f}s')

    say(f'=== run_all {time.strftime("%Y-%m-%d %H:%M")} | stages {stages} | backbones {backbones} | '
        f'smoke {args.smoke} | results {C.RESULTS}')
    for stage in stages:
        say(f'\n=================== stage {stage} ===================')
        if stage == 'check':
            run('check_data.py', models=False)
        elif stage == 'cache':
            run('build_cache.py', workers=True, models=False)
        elif stage == 'clinical':
            run('fit_fusion.py', '--stage', 'A', models=False)
        elif stage == 'two_stage':
            for experiment in C.EXPERIMENTS:
                run('train.py', '--pipeline', 'two_stage', '--model-set', f'{experiment}_image', device=True, workers=True)
                run('extract_features.py', '--experiment', experiment, device=True, workers=True)
                run('fit_fusion.py', '--stage', experiment)
        elif stage == 'end_to_end':
            run('end_to_end.py', device=True, workers=True)
        elif stage == 'evaluate':
            run('evaluate.py', models=False)
    say(f'\nAll requested stages finished in {(time.perf_counter() - started) / 60:.1f} min.')
    say(f'Results: {C.SUMMARY_DIR}; log: {C.LOG_DIR / "run_all.log"}')
    log.close()


if __name__ == '__main__':
    main()
