"""Apply the V1 path check to a separately obtained rgthree checkout."""
from pathlib import Path
import sys

target = Path(sys.argv[1]) / 'py/power_lora_loader.py'
before = "          lora = get_lora_by_filename(value['lora'], log_node=self.NAME)"
after = """          requested = value['lora'].replace(chr(92), '/')
          if '/' in requested:
            if requested not in folder_paths.get_filename_list('loras'):
              raise ValueError(f'Enabled LoRA not present at its requested relative path: {requested}')
            lora = requested
          else:
            lora = get_lora_by_filename(requested, log_node=self.NAME)
          if lora is None:
            raise ValueError(f'Enabled LoRA not found: {requested}')"""
code = target.read_text()
if after in code and before not in code:
    sys.exit(0)
if code.count(before) != 1 or 'import folder_paths' not in code:
    sys.exit('Unknown rgthree loader revision. Inspect before adapting.')
target.write_text(code.replace(before, after))
