"""User profile and filter parameters, shared by both front-ends."""

import json
import os

from .log import log

PREF_PATH = os.path.join(os.path.expanduser("~"), ".cvd_app_prefs.json")

DEFAULTS = {
    'cvd_type': 'protan',
    'severity': 1.0,
    'alpha': 1.0,
    'mode': 'Дальтонізація',
    'clahe': False,
    'auto_alpha': False,
    'modulate': False,
    'mod_amp': 0.5,
    'mod_freq': 2.0,
    'mod_wave': 'Синус',
    'cursor': True,
    'monitor_idx': 0,
    'theme': 'day',
    'setup_done': False,
    'start_filter_on_launch': False,
}


class Settings:
    """Flat key/value store backed by ~/.cvd_app_prefs.json.

    The filter reads these attributes once per frame, so a change made
    anywhere in the interface takes effect on the next frame without any
    restart or explicit apply step.
    """

    def __init__(self):
        self._data = dict(DEFAULTS)
        self.load()

    def load(self):
        try:
            with open(PREF_PATH, 'r', encoding='utf-8') as f:
                stored = json.load(f)
            for k, v in stored.items():
                self._data[k] = v
        except Exception:
            pass

    def save(self):
        try:
            data = {}
            if os.path.exists(PREF_PATH):
                with open(PREF_PATH, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            data.update(self._data)
            with open(PREF_PATH, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=1)
        except Exception as e:
            log(f"pref save failed: {e}")

    def __getattr__(self, name):
        try:
            return self.__dict__['_data'][name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        if name.startswith('_'):
            super().__setattr__(name, value)
        else:
            self._data[name] = value
