"""UI texts in every language of the app. The log and the output files stay in English."""

LANGUAGES = ('en', 'uk')
DEFAULT_LANGUAGE = 'en'

# Short label of each language on the language switch, and its full name in the tooltip, both in that language
LANGUAGE_CODES = {
    'en': 'EN',
    'uk': 'УКР',
}
LANGUAGE_NAMES = {
    'en': 'English',
    'uk': 'Українська',
}

TEXTS = {
    'en': {
        'window_title': 'TSR Video Processor',
        'no_video': 'Drop a video here or press Load Video',
        'no_signs': 'No signs seen yet',
        'conditions': 'Conditions',
        'weather': 'Weather',
        'confidence': 'Confidence',
        'signs': 'Signs',
        'not_available': 'N/A',
        'load_video': 'Load Video',
        'play': 'Play',
        'pause': 'Pause',
        'stop': 'Stop',
        'open_video': 'Open Video',
        'video_files': 'Video Files',
        'predicted': 'predicted',
        'in_view': 'in view',
        'video_not_opened': 'Could not open video:\n{name}',
        'models_not_found': 'Model files not found:\n{files}',
        'models_not_loaded': 'Could not load the models:\n{error}',
    },
    'uk': {
        'window_title': 'TSR — обробка відео',
        'no_video': 'Перетягніть відео сюди або натисніть «Відкрити відео»',
        'no_signs': 'Знаків ще не виявлено',
        'conditions': 'Умови',
        'weather': 'Погода',
        'confidence': 'Впевненість',
        'signs': 'Знаки',
        'not_available': 'Н/Д',
        'load_video': 'Відкрити відео',
        'play': 'Відтворити',
        'pause': 'Пауза',
        'stop': 'Стоп',
        'open_video': 'Відкрити відео',
        'video_files': 'Відеофайли',
        'predicted': 'прогноз',
        'in_view': 'у кадрі',
        'video_not_opened': 'Не вдалося відкрити відео:\n{name}',
        'models_not_found': 'Не знайдено файли моделей:\n{files}',
        'models_not_loaded': 'Не вдалося завантажити моделі:\n{error}',
    },
}

# Weather conditions of the method (config.settings.WEATHER_CONDITIONS)
WEATHER_NAMES = {
    'en': {'clear': 'Clear', 'rain': 'Rain', 'fog': 'Fog', 'snow': 'Snow'},
    'uk': {'clear': 'Ясно', 'rain': 'Дощ', 'fog': 'Туман', 'snow': 'Сніг'},
}


def check_language(language):
    if language not in LANGUAGES:
        raise ValueError(f'Unknown language: {language}, expected one of {list(LANGUAGES)}')
    return language


def tr(language, key, **values):
    text = TEXTS[language][key]
    return text.format(**values) if values else text


def weather_name(language, weather):
    return WEATHER_NAMES[language].get(weather, str(weather).capitalize())
