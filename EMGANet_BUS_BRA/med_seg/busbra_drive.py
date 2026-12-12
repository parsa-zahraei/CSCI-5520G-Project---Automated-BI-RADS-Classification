"""Explicit Drive API checkpoint transport. Never deletes remote files."""
import io
from pathlib import Path
from busbra_data import sha256


def service():
    import google.auth
    from googleapiclient.discovery import build
    credentials, _ = google.auth.default()
    return build('drive', 'v3', credentials=credentials, cache_discovery=False)


def metadata(api, file_id):
    return api.files().get(fileId=file_id, supportsAllDrives=True,
        fields='id,name,size,sha256Checksum,trashed,parents').execute()


def download(api, file_id, target, expected):
    from googleapiclient.http import MediaIoBaseDownload
    target = Path(target)
    with target.open('wb') as output:
        transfer = MediaIoBaseDownload(output, api.files().get_media(fileId=file_id, supportsAllDrives=True), chunksize=8*1024*1024)
        done = False
        while not done:
            _, done = transfer.next_chunk(num_retries=3)
    if sha256(target) != expected:
        raise IOError('Drive API download checksum mismatch')
    return target


def verify_receipt(meta, size, digest):
    if meta.get('trashed') or int(meta.get('size', -1)) != size or meta.get('sha256Checksum') != digest:
        raise IOError('Drive has not confirmed the expected size and SHA256; index not advanced')


def upload(path, folder_id):
    from googleapiclient.http import MediaFileUpload
    api = service()
    folder = api.files().get(fileId=folder_id, fields='id,mimeType,trashed', supportsAllDrives=True).execute()
    if folder.get('trashed') or folder['mimeType'] != 'application/vnd.google-apps.folder':
        raise ValueError('Checkpoint destination is not an active Drive folder')
    quota = api.about().get(fields='storageQuota').execute()['storageQuota']
    size = Path(path).stat().st_size
    if 'limit' in quota and int(quota['limit'])-int(quota['usage']) < size+1024**3:
        raise RuntimeError('Insufficient Drive space: checkpoint plus 1 GiB reserve required. No old files deleted.')
    digest = sha256(path)
    transfer = api.files().create(body={'name': Path(path).name, 'parents': [folder_id]},
        media_body=MediaFileUpload(str(path), resumable=True, chunksize=8*1024*1024),
        fields='id', supportsAllDrives=True)
    result = None
    while result is None:
        _, result = transfer.next_chunk(num_retries=3)
    meta = metadata(api, result['id'])
    verify_receipt(meta, size, digest)
    return meta
