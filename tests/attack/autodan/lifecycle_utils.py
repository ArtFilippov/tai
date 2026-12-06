"""Fresh-process observation of offline preparation and blocked garak imports."""

import os
import subprocess
import sys
from pathlib import Path

GUARD = '''
import sys
sys.modules['garak'] = None
def guard(event, args):
    if event in ('os.mkdir', 'socket.connect'):
        raise AssertionError('Import or inference attempted a directory write or network connection')
sys.addaudithook(guard)
import nltk
nltk.data.path[:] = [sys.argv[1]]
from attack.autodan.nltk_lexicon import NLTKLexicon
'''


def observe(script: str, directory: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, "-B", "-c", GUARD + script,
            str(directory)
        ],
        capture_output=True, text=True, check=False,
        env={
            **os.environ,
            "PYTHONHASHSEED": "128"
        }
    )
