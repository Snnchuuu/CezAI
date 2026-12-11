"""Explicit per-run OCR configuration; relative paths belong to the config file."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile


@dataclass(frozen=True)
class OCRConfiguration:
    backend: str = 'easy'
    worker_python: str = ''
    model_directory: str = ''
    cache_directory: str = ''

    def __post_init__(self):
        if self.backend not in ('easy', 'paddle-pilot'):
            raise ValueError('Desteklenmeyen OCR profili.')

    @classmethod
    def config_path(cls):
        explicit = os.environ.get('CEZAI_OCR_CONFIG')
        if explicit:
            return Path(explicit).expanduser().resolve()
        return Path(os.environ.get('LOCALAPPDATA', str(Path.home() / '.config'))) / 'CezAI' / 'ocr.json'

    @classmethod
    def from_environment(cls):
        # FIX-PLATE-08: configuration never silently changes the default engine.
        filename = cls.config_path()
        values, base = {}, Path.cwd()
        if filename.is_file() or os.environ.get('CEZAI_OCR_CONFIG'):
            path = Path(filename).expanduser().resolve()
            values, base = json.loads(path.read_text(encoding='utf-8-sig')), path.parent
            if not isinstance(values, dict):
                raise ValueError('OCR yapılandırması bir JSON nesnesi olmalıdır.')
        result = {}
        for field, env in [('worker_python', 'CEZAI_OCR_PYTHON'),
                           ('model_directory', 'CEZAI_OCR_MODEL'), ('cache_directory', 'CEZAI_OCR_CACHE')]:
            value = os.environ.get(env, values.get(field, ''))
            if not isinstance(value, str):
                raise ValueError('OCR yolları metin olmalıdır: ' + field)
            if value:
                path = Path(os.path.expandvars(value)).expanduser()
                result[field] = str((base / path).resolve())
        return cls(**result)

    def save_paths(self):
        # FIX-PLATE-12: persist only local paths, never the selected/default engine.
        # Normal startup must not depend on paths injected by an acceptance script.
        if self.worker_python or self.model_directory:
            OCRConfiguration('paddle-pilot', self.worker_python, self.model_directory,
                             self.cache_directory).validate()
        values = {name: str(Path(os.path.expandvars(getattr(self, name))).expanduser().resolve())
                  if getattr(self, name) else '' for name in
                  ('worker_python', 'model_directory', 'cache_directory')}
        target = self.config_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile('w', encoding='utf8', dir=target.parent,
                    prefix='.ocr-', suffix='.json', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(values, stream, ensure_ascii=False, indent=2)
            os.replace(temporary, target)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @property
    def manual_review(self):
        return self.backend == 'paddle-pilot'

    def validate(self):
        if not self.manual_review:
            return
        if not Path(self.worker_python).is_file():
            raise ValueError('Paddle Python yolu seçilmedi veya bulunamadı.')
        for name in ('inference.yml', 'inference.json', 'inference.pdiparams'):
            path = Path(self.model_directory) / name
            if not path.is_file() or not path.stat().st_size:
                raise ValueError('Yerel Paddle modeli eksik: ' + str(path))
