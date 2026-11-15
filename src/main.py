import argparse
import logging
import sys

from PyQt5.QtWidgets import QApplication, QMessageBox

from config.logging_setup import setup_logging
from config.settings import DEFAULT_CONFIG, check_model_files, load_settings
from ui.i18n import check_language, tr

logger = logging.getLogger(__name__)

def main():
  parser = argparse.ArgumentParser(description='Adaptive traffic sign recognition in adverse weather')
  parser.add_argument('--config', default=DEFAULT_CONFIG, help='YAML file with the method parameters')
  args = parser.parse_args()

  settings = load_settings(args.config)
  setup_logging(settings['paths']['log_dir'])
  logger.info('Config %s, device %s', args.config, settings['device'].torch)

  language = check_language(settings['ui']['language'])

  app = QApplication(sys.argv)

  missing = check_model_files(settings)
  if missing:
    logger.error('Model files not found: %s', ', '.join(missing))
    QMessageBox.critical(None, 'TSR', tr(language, 'models_not_found', files='\n'.join(missing)))
    sys.exit(1)

  # Imported here so the models are loaded only after the files were checked
  from video.app_pipeline import AppPipeline
  from ui.main_window import App

  try:
    pipeline = AppPipeline(settings)
  except Exception as error:
    logger.exception('Could not load the models')
    QMessageBox.critical(None, 'TSR', tr(language, 'models_not_loaded', error=error))
    sys.exit(1)

  window = App(pipeline, settings)
  window.show()
  sys.exit(app.exec_())

if __name__ == '__main__':
  main()
