# from google_drive.google_drive_service import GoogleDriveService
# import matplotlib.pyplot as plt
from weather_recognition.weather_recognition import wr

IMAGE_PATH = './rain.jpeg'

def main():
  # manager = GoogleDriveService()
  # manager.list_files()

  # manager.download_file_by_path(
  #   path='trc-versions/trc-v1/weights/best.pt',
  #   destination='./src/weights/best.pt'
  # )

  # manager.download_file(
  #   file_id='1ErVlpMznybvnLMl8fP03BbkwMCiX6yVo',
  #   destination='./weights/best.pt'
  # )

  predictedClass, conf = wr.predict(IMAGE_PATH)
  print(f'Predicted Class: {predictedClass} ({conf * 100} %)')

if __name__ == '__main__':
  main()
