import os
from io import BytesIO

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

# If modifying these scopes, delete the file token.json.
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

class GoogleDriveService:
  credentials = None

  def __init__(self):
    creds = None

    if os.path.exists('token.json'):
      creds = Credentials.from_authorized_user_file("token.json", SCOPES)
    if not creds or not creds.valid:
      if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
      else:
        flow = InstalledAppFlow.from_client_secrets_file(
            "credentials.json", SCOPES
        )
        creds = flow.run_local_server(port=0)

      # Save the credentials for the next run
      with open("token.json", "w") as token:
        token.write(creds.to_json())
    
    self.credentials = creds

  def _get_service(self):
    return build("drive", "v3", credentials=self.credentials)

  def list_files(self, page_size=10):
    try:
      results = (
          self._get_service()
          .files()
          .list(pageSize=page_size, fields="nextPageToken, files(id, name)")
          .execute()
      )
      items = results.get("files", [])

      if not items:
        print("No files found.")
        return []

      print("Files:")
      for item in items:
        print(f"{item['name']} ({item['id']})")
      return items
    except HttpError as error:
      print(f"An error occurred: {error}")
      return []
  
  def find_id_by_path(self, path: str, parent_id='root'):
    parts = path.strip("/").split("/")
    service = self._get_service()
    current_parent = parent_id

    for part in parts:
      query = f"name = '{part}' and '{current_parent}' in parents and trashed = false"
      results = service.files().list(
        q=query,
        fields='files(id, name, mimeType)'
      ).execute()
      items = results.get('files', [])

      if not items:
        raise FileNotFoundError(f"'{part}' not found in path '{path}'")
      
      current_parent = items[0]['id']

    return current_parent

  def download_file(self, file_id: str, destination: str) -> str:
    try:
      service = self._get_service()

      request = service.files().get_media(fileId=file_id)

      buffer = BytesIO()
      downloader = MediaIoBaseDownload(buffer, request)
      done = False
      while not done:
        _, done = downloader.next_chunk()

      parent_dir = os.path.dirname(destination)
      if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

      with open(destination, "wb") as file:
        file.write(buffer.getvalue())

      print(f"Downloaded to {destination}")

      return destination
    except HttpError as error:
      print(f"An error occurred: {error}")
      raise
  
  def download_file_by_path(self, path: str, destination: str, parent_id='root'):
    file_id = self.find_id_by_path(path, parent_id)
    self.download_file(file_id, destination)
