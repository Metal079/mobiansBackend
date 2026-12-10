"""Add availability monitoring to the existing MyBot class, preserving other edits."""

import argparse
import ast
from pathlib import Path
import shutil


def patch_bot(source):
    marker = "# Mobians generation availability monitoring"
    if marker in source:
        return source
    tree = ast.parse(source)
    bot = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'MyBot')
    methods = {node.name: node for node in bot.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for name in ('__init__', 'setup_hook', 'close'):
        if name not in methods:
            raise ValueError(f'MyBot.{name} is missing; inspect the deployed source before changing it')
    lines = source.splitlines(keepends=True)
    insertions = [
        (methods['__init__'].end_lineno, '        self.generation_monitor_task = None\n'),
        (methods['setup_hook'].end_lineno,
         '        '+marker+'\n'
         '        self.generation_monitor_task = asyncio.create_task(run_bot_monitor(self, DSN), name="generation-availability-monitor")\n'),
        (methods['close'].body[0].lineno - 1,
         '        if self.generation_monitor_task is not None:\n'
         '            self.generation_monitor_task.cancel()\n'
         '            with contextlib.suppress(asyncio.CancelledError):\n'
         '                await self.generation_monitor_task\n'),
    ]
    for index, content in sorted(insertions, reverse=True):
        lines.insert(index, content)
    updated = 'import asyncio\nimport contextlib\nfrom generation_monitor import run_bot_monitor\n' + ''.join(lines)
    compile(updated, 'index.py', 'exec')
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bot', required=True, type=Path)
    parser.add_argument('--module', required=True, type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    source = args.bot.read_text(encoding='utf-8')
    updated = patch_bot(source)
    compile(args.module.read_text(encoding='utf-8'), 'generation_monitor.py', 'exec')
    if args.check:
        print('Bot hooks and monitoring module validated; no files changed')
        return
    backup = args.bot.with_name(args.bot.name + '.before-generation-monitor-20260927')
    if not backup.exists():
        shutil.copy2(args.bot, backup)
    if args.module.resolve() != args.bot.with_name('generation_monitor.py').resolve():
        shutil.copy2(args.module, args.bot.with_name('generation_monitor.py'))
    temporary = args.bot.with_suffix('.monitor.tmp')
    temporary.write_text(updated, encoding='utf-8')
    temporary.replace(args.bot)
    print('Existing bot updated. Backup:', backup)
    print('Restart the existing bot deployment once to activate operator DMs.')


if __name__ == '__main__':
    main()
