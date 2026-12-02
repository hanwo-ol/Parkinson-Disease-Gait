import json
import os
from pathlib import Path

class ConfigManager:
    def __init__(self, config_path=None):
        self.config = {}
        if config_path and os.path.exists(config_path):
            self.load_config(config_path)
        else:
            # Load default config if exists
            default_path = Path(__file__).parent / "default_config.json"
            if default_path.exists():
                self.load_config(default_path)

    def load_config(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.config.update(data)

    def get(self, section, key=None, default=None):
        if section not in self.config:
            return default
        if key is None:
            return self.config[section]
        return self.config[section].get(key, default)

    def override_with_args(self, args):
        """Override configuration with command line arguments if provided."""
        if hasattr(args, 'run_stage1') and args.run_stage1 is not None:
            self.config.setdefault('pipeline_toggles', {})['run_stage1'] = args.run_stage1
        if hasattr(args, 'run_stage2') and args.run_stage2 is not None:
            self.config.setdefault('pipeline_toggles', {})['run_stage2'] = args.run_stage2
        if hasattr(args, 'run_stage3') and args.run_stage3 is not None:
            self.config.setdefault('pipeline_toggles', {})['run_stage3'] = args.run_stage3
        if hasattr(args, 'load_from_cache') and args.load_from_cache is not None:
            self.config.setdefault('pipeline_toggles', {})['load_from_cache'] = args.load_from_cache
