import argparse
import json
from pathlib import Path

from .field.contracts import case
from .field.service import benchmark, block_scale, replay
from .interface.routes import Terminal
from .interface.service import serve


def demonstration(terminal):
    sample = dict(case(), name='dock-lesson')
    _, preview = terminal.request('POST', '/preview', sample)
    _, plan = terminal.request('POST', '/plan', sample)
    _, train = terminal.request('POST', '/training', {'name': plan['plan'], 'candidates': ['marina-easy']})
    _, held = terminal.request('POST', '/witness', {'name': plan['plan'], 'candidates': ['ridge-hard']})
    _, state = terminal.request('GET', '/model?cycle=harbor-language', {})
    return {'prepared': preview, 'training': train, 'witness': held, 'model': state}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Cross-language dual-tower contrastive training desk')
    parser.add_argument('--journal', type=Path, default=Path('echopairs.db'))
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('demo')
    api = commands.add_parser('request')
    api.add_argument('method', choices=['GET', 'POST'])
    api.add_argument('path')
    api.add_argument('body', type=Path, nargs='?')
    for name in ('bench', 'fuzz', 'sweep'):
        command = commands.add_parser(name)
        command.add_argument('--size', type=int, default=160)
        command.add_argument('--seed', type=int, default=23)
        command.add_argument('--passes', type=int, default=6)
    daemon = commands.add_parser('serve')
    daemon.add_argument('--bind', default='127.0.0.1')
    daemon.add_argument('--port', type=int, default=21283)
    args = parser.parse_args(argv)
    terminal = Terminal(args.journal)
    code = 200
    try:
        if args.command == 'serve':
            serve(args.journal, args.bind, args.port)
            return 0
        if args.command == 'request':
            data = json.loads(args.body.read_text(encoding='utf-8')) if args.body else {}
            code, result = terminal.request(args.method, args.path, data)
        elif args.command == 'demo':
            result = demonstration(terminal)
        else:
            tool = {'bench': benchmark, 'fuzz': replay, 'sweep': block_scale}[args.command]
            result = tool(args.size, args.seed, args.passes)
            if result.get('equal') is False:
                code = 400
    except (ValueError, OSError) as exc:
        code, result = 400, {'status': 'invalid', 'detail': str(exc)}
    print(json.dumps(result, allow_nan=False, sort_keys=True, ensure_ascii=False))
    return int(code >= 400)


if __name__ == '__main__':
    raise SystemExit(main())
