# load_s3_docs.py 

import boto3 

import os 

  

class S3Downloader: 

    """Handles downloading files from AWS S3 bucket.""" 

     

    def __init__(self, bucket_name: str = "raggy-1", local_path: str = "./data"): 

        self.bucket_name = bucket_name 

        self.local_path = local_path 

        self.s3_client = boto3.client("s3") 

        os.makedirs(self.local_path, exist_ok=True) 

     

    def download_pdf(self, filename: str) -> str: 

        """Download a PDF file from S3 to local storage.""" 

        local_file = os.path.join(self.local_path, filename) 

        try: 

            self.s3_client.download_file(self.bucket_name, filename, local_file) 

            print(f"Downloaded {filename} to {self.local_path}") 

            return local_file 

        except Exception as e: 

            print(f"Error downloading {filename}: {e}") 

            raise 