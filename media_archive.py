"""Keep validated image bytes out of Markdown so revision diffs remain readable."""

import base64
from hashlib import sha256
from html import escape
from io import BytesIO
import re

from PIL import Image


IMAGE_DATA = re.compile(r"data:image/[a-z0-9.+-]+;base64,(.*)", re.I | re.S)
EXTENSIONS = {"PNG": "png", "GIF": "gif", "JPEG": "jpg", "WEBP": "webp", "BMP": "bmp", "TIFF": "tiff"}
NAME = re.compile(r"(?P<sha>[a-f0-9]{64})\.(?:png|gif|jpg|webp|bmp|tiff)")
REVISION_ASSET_PREFIX = "../../../assets/"
LATEST_ASSET_PREFIX = "../../assets/"


class MediaArchive:
    def __init__(self, directory):
        self.directory = directory
        self.files = {}
        self.sources = {}
        self.formulas = {}

    def render(self, node):
        source = node.get("src", "")
        if not source and node.get("data-script"):
            return escape(node["data-script"], quote=False)
        filename = self.sources.get(source)
        if filename is None:
            match = IMAGE_DATA.fullmatch(source)
            if not match:
                raise ValueError("Image is not an embedded KCSC image; this revision needs review")
            try:
                data = base64.b64decode(re.sub(r"\s+", "", match[1]), validate=True)
                if len(data) > 20_000_000:
                    raise ValueError("Image exceeds archive limit")
                with Image.open(BytesIO(data)) as image:
                    extension = EXTENSIONS[image.format]
                    image.load()
            except (ValueError, OSError, KeyError, Image.DecompressionBombError) as exc:
                raise ValueError("Image could not be decoded and verified") from exc
            filename = f"{sha256(data).hexdigest()}.{extension}"
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / filename
            path.write_bytes(data)
            self.files[filename] = path
            self.sources[source] = filename
        script = node.get("data-script", "").strip()
        if script:
            self.formulas.setdefault(filename, script)
        alt = escape(node.get("alt") or script or "KCSC image", quote=True)
        return f'<img src="{REVISION_ASSET_PREFIX}{filename}" alt="{alt}">'


def latest_document(markdown):
    return markdown.replace(f'<img src="{REVISION_ASSET_PREFIX}', f'<img src="{LATEST_ASSET_PREFIX}')


def verified_media(path, filename):
    match = NAME.fullmatch(filename)
    if not match or not path.is_file():
        raise ValueError(f"Missing or invalid archived image: {filename}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != match["sha"]:
        raise ValueError(f"Archived image hash mismatch: {filename}")
    return data
