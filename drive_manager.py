import os
import sys
import shutil
from config import DRIVE_FOLDER_NAME

class DriveManager:
    def __init__(self):
        self.drive = None
        self.colab_mode = False
        self.authenticate()

    def authenticate(self):
        # Check if running in Colab
        if 'google.colab' in sys.modules:
            from google.colab import drive
            if not os.path.exists('/content/drive'):
                drive.mount('/content/drive')
            self.colab_mode = True
            print("Running in Google Colab. Drive mounted.")
        else:
            self.colab_mode = False
            try:
                from pydrive2.auth import GoogleAuth
                from pydrive2.drive import GoogleDrive

                gauth = GoogleAuth()

                # Try to use Service Account if available
                if os.path.exists("service_account.json"):
                    from oauth2client.service_account import ServiceAccountCredentials
                    scope = ["https://www.googleapis.com/auth/drive"]
                    gauth.auth_method = 'service'
                    gauth.credentials = ServiceAccountCredentials.from_json_keyfile_name('service_account.json', scope)
                    print("Authenticated using Service Account.")
                else:
                    # Try to load saved credentials
                    # Expecting 'mycreds.txt' or similar storage mechanism handling
                    if os.path.exists("mycreds.txt"):
                        gauth.LoadCredentialsFile("mycreds.txt")

                    if gauth.credentials is None:
                        # If no creds, we rely on client_secrets.json existing for OAuth
                        if os.path.exists("client_secrets.json"):
                            # This will open a browser for auth
                            gauth.LocalWebserverAuth()
                        else:
                            print("Warning: No 'service_account.json' or 'client_secrets.json' found. Drive integration may fail.")
                            return
                    elif gauth.access_token_expired:
                        gauth.Refresh()
                    else:
                        gauth.Authorize()

                    gauth.SaveCredentialsFile("mycreds.txt")
                    print("Authenticated with Google Drive via PyDrive2 (User Auth).")

                self.drive = GoogleDrive(gauth)
            except Exception as e:
                print(f"Failed to authenticate with Google Drive: {e}")

    def upload_file(self, file_path, folder_name=DRIVE_FOLDER_NAME):
        if not os.path.exists(file_path):
            print(f"File {file_path} does not exist.")
            return None

        if self.colab_mode:
            dest_dir = f"/content/drive/MyDrive/{folder_name}"
            if not os.path.exists(dest_dir):
                os.makedirs(dest_dir)
            filename = os.path.basename(file_path)
            dest_path = os.path.join(dest_dir, filename)
            shutil.copy(file_path, dest_path)
            print(f"File saved to {dest_path}")
            return dest_path

        elif self.drive:
            try:
                folder_id = self._get_folder_id(folder_name)
                filename = os.path.basename(file_path)

                # Check if file exists to update it or create new
                file_list = self.drive.ListFile({'q': f"title='{filename}' and '{folder_id}' in parents and trashed=false"}).GetList()

                if file_list:
                    file1 = file_list[0]
                    print(f"Updating existing file {filename}...")
                else:
                    file1 = self.drive.CreateFile({'title': filename, 'parents': [{'id': folder_id}]})
                    print(f"Creating new file {filename}...")

                file1.SetContentFile(file_path)
                file1.Upload()
                print(f"File uploaded to Google Drive with ID: {file1['id']}")
                return file1['id']
            except Exception as e:
                print(f"Error uploading to Drive: {e}")
                return None
        else:
             print("Drive not authenticated. Skipping upload.")
             return None

    def download_file(self, filename, local_path, folder_name=DRIVE_FOLDER_NAME):
        if self.colab_mode:
            src_path = f"/content/drive/MyDrive/{folder_name}/{filename}"
            if os.path.exists(src_path):
                shutil.copy(src_path, local_path)
                print(f"File copied from {src_path} to {local_path}")
                return True
            print(f"File {src_path} not found in Colab Drive.")
            return False

        elif self.drive:
            try:
                folder_id = self._get_folder_id(folder_name)
                file_list = self.drive.ListFile({'q': f"title='{filename}' and '{folder_id}' in parents and trashed=false"}).GetList()
                if file_list:
                    file_obj = file_list[0]
                    file_obj.GetContentFile(local_path)
                    print(f"Downloaded {filename} to {local_path}")
                    return True
                else:
                    print(f"File {filename} not found in Drive folder {folder_name}.")
                    return False
            except Exception as e:
                print(f"Error downloading from Drive: {e}")
                return False
        else:
             print("Drive not authenticated. Skipping download.")
             return False

    def _get_folder_id(self, folder_name):
        # Look for the folder
        file_list = self.drive.ListFile({'q': f"title='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"}).GetList()
        if file_list:
            return file_list[0]['id']
        else:
            # Create the folder
            folder = self.drive.CreateFile({'title': folder_name, 'mimeType': 'application/vnd.google-apps.folder'})
            folder.Upload()
            print(f"Created new folder '{folder_name}' with ID: {folder['id']}")
            return folder['id']
