from google_drive.google_drive_service import GoogleDriveService
import matplotlib.pyplot as plt
from weather_recognition.weather_recognition import wr
from video.video_processor import video_proc

IMAGE_PATH = './lightning.jpg'

def main():
  # manager = GoogleDriveService()
  # manager.list_files()

  # manager.download_file_by_path(
  #   path='tsr/weather_recognition/best_wrw.pth',
  #   destination='./best_wrw.pth'
  # )

  # predictedClass, conf = wr.predict(IMAGE_PATH)
  # print(f'Predicted Class: {predictedClass} ({conf * 100} %)')

  video_proc('./test.mp4')

if __name__ == '__main__':
  main()
