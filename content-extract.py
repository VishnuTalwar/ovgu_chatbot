import requests
from bs4 import BeautifulSoup
import os
import json
from urllib.parse import urljoin, urlparse
import pdfplumber  # For PDF extraction
import logging
from pathlib import Path
import time
import random
import argparse
import signal
import sys
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
from requests.exceptions import RequestException, Timeout, ConnectionError

# ======= CONFIG =======
INPUT_FILE = "/Users/deepaktalwar/Desktop/OVGU-Bot/crawl_data/ovgu_links.txt"
BASE_DIR = Path("./OVGU-Bot")
OUTPUT_FILE = "ovgu_content.jsonl"
LOG_FILE = "extraction_log.txt"
FAILED_URLS_FILE = "failed_urls.txt"
CHECKPOINT_FILE = "extraction_checkpoint.json"
PROCESSED_URLS_FILE = "processed_urls.txt"

# Timeout settings
REQUEST_TIMEOUT = 30  # seconds
RETRY_ATTEMPTS = 3
BACKOFF_FACTOR = 1.0

# Create directories
BASE_DIR.mkdir(exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ======= CHECKPOINT MANAGEMENT =======
class CheckpointManager:
    def __init__(self):
        self.checkpoint_file = CHECKPOINT_FILE
        self.processed_urls_file = PROCESSED_URLS_FILE
        self.processed_urls = set()
        self.current_index = 0
        self.statistics = {
            'successful_count': 0,
            'failed_count': 0,
            'start_time': time.time(),
            'last_save_time': time.time()
        }

    def load_checkpoint(self):
        """Load existing checkpoint if available"""
        try:
            if os.path.exists(self.checkpoint_file):
                with open(self.checkpoint_file, 'r') as f:
                    data = json.load(f)
                    self.current_index = data.get('current_index', 0)
                    self.statistics = data.get('statistics', self.statistics)
                    logger.info(f"Loaded checkpoint: resuming from index {self.current_index}")
                    return True
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
        return False

    def load_processed_urls(self):
        """Load list of already processed URLs"""
        try:
            if os.path.exists(self.processed_urls_file):
                with open(self.processed_urls_file, 'r') as f:
                    self.processed_urls = set(line.strip() for line in f if line.strip())
                    logger.info(f"Loaded {len(self.processed_urls)} already processed URLs")
        except Exception as e:
            logger.error(f"Failed to load processed URLs: {e}")

    def save_checkpoint(self, current_index):
        """Save current progress"""
        try:
            self.current_index = current_index
            self.statistics['last_save_time'] = time.time()

            checkpoint_data = {
                'current_index': current_index,
                'statistics': self.statistics,
                'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
            }

            with open(self.checkpoint_file, 'w') as f:
                json.dump(checkpoint_data, f, indent=2)

            logger.info(f"Checkpoint saved at index {current_index}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")

    def mark_url_processed(self, url):
        """Mark a URL as processed"""
        self.processed_urls.add(url)
        try:
            with open(self.processed_urls_file, 'a') as f:
                f.write(f"{url}\n")
        except Exception as e:
            logger.error(f"Failed to log processed URL: {e}")

    def is_url_processed(self, url):
        """Check if URL has already been processed"""
        return url in self.processed_urls

    def update_statistics(self, success=True):
        """Update processing statistics"""
        if success:
            self.statistics['successful_count'] += 1
        else:
            self.statistics['failed_count'] += 1

    def get_progress_report(self, total_urls):
        """Get current progress report"""
        total_processed = self.statistics['successful_count'] + self.statistics['failed_count']
        success_rate = (self.statistics['successful_count'] / total_processed * 100) if total_processed > 0 else 0
        elapsed_time = time.time() - self.statistics['start_time']

        return {
            'total_urls': total_urls,
            'current_index': self.current_index,
            'successful': self.statistics['successful_count'],
            'failed': self.statistics['failed_count'],
            'success_rate': success_rate,
            'elapsed_time': elapsed_time,
            'remaining_urls': total_urls - self.current_index
        }


# ======= SIGNAL HANDLING =======
def setup_signal_handlers(checkpoint_manager):
    """Setup graceful exit handlers"""

    def signal_handler(sig, frame):
        logger.info("Received interrupt signal. Saving checkpoint and exiting...")
        checkpoint_manager.save_checkpoint(checkpoint_manager.current_index)
        logger.info("Checkpoint saved. You can resume later with --resume flag.")
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


# ======= HELPERS =======
def create_robust_session():
    """Create a requests session with retry capability and longer timeouts"""
    session = requests.Session()

    retries = Retry(
        total=RETRY_ATTEMPTS,
        backoff_factor=BACKOFF_FACTOR,
        status_forcelist=[429, 500, 502, 503, 504, 522, 524],
        allowed_methods=["GET"],
        raise_on_status=False
    )

    adapter = HTTPAdapter(max_retries=retries)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Accept-Encoding': 'gzip, deflate',
        'Connection': 'keep-alive',
        'Upgrade-Insecure-Requests': '1',
    })

    return session


def safe_request(session, url, max_retries=3):
    """Make a safe request with multiple timeout strategies"""
    timeouts = [15, 30, 60]

    for attempt in range(max_retries):
        timeout = timeouts[min(attempt, len(timeouts) - 1)]

        try:
            logger.debug(f"Attempting to fetch {url} (attempt {attempt + 1}/{max_retries}, timeout: {timeout}s)")

            response = session.get(
                url,
                timeout=timeout,
                allow_redirects=True,
                stream=False
            )

            response.raise_for_status()
            logger.debug(f"Successfully fetched {url} ({len(response.content)} bytes)")
            return response

        except Timeout:
            logger.warning(f"Timeout on attempt {attempt + 1} for {url} (timeout: {timeout}s)")
            if attempt < max_retries - 1:
                wait_time = random.uniform(2, 5) * (attempt + 1)
                time.sleep(wait_time)
            continue

        except ConnectionError as e:
            logger.warning(f"Connection error on attempt {attempt + 1} for {url}: {e}")
            if attempt < max_retries - 1:
                wait_time = random.uniform(3, 7) * (attempt + 1)
                time.sleep(wait_time)
            continue

        except RequestException as e:
            logger.error(f"Request error on attempt {attempt + 1} for {url}: {e}")
            if attempt < max_retries - 1:
                time.sleep(random.uniform(1, 3))
            continue

        except Exception as e:
            logger.error(f"Unexpected error on attempt {attempt + 1} for {url}: {e}")
            break

    logger.error(f"All {max_retries} attempts failed for {url}")
    return None


def extract_text_from_pdf(path):
    """Extract text from a PDF file using pdfplumber"""
    try:
        text = []
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text.append(page_text)

        result = "\n".join(text)
        logger.debug(f"PDF extracted: {path} ({len(result)} characters)")
        return result
    except Exception as e:
        logger.error(f"PDF read error: {path} - {e}")
        return ""


def download_file(session, url, dest_path, max_retries=2):
    """Download a file with improved error handling"""
    for attempt in range(max_retries):
        try:
            timeout = 45 if attempt == 0 else 90

            logger.debug(f"Downloading file: {url} (attempt {attempt + 1}/{max_retries})")

            response = session.get(url, timeout=timeout, stream=True)
            response.raise_for_status()

            with open(dest_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            logger.debug(f"Downloaded: {url} -> {dest_path}")
            return True

        except Timeout:
            logger.warning(f"Download timeout on attempt {attempt + 1} for {url}")
            if attempt < max_retries - 1:
                time.sleep(random.uniform(2, 5))
            continue

        except Exception as e:
            logger.error(f"Download error on attempt {attempt + 1} for {url}: {e}")
            if attempt < max_retries - 1:
                time.sleep(random.uniform(1, 3))
            continue

    logger.error(f"Failed to download {url} after {max_retries} attempts")
    return False


def save_entries_batch(entries):
    """Save entries in batches"""
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.info(f"Saved batch of {len(entries)} entries to {OUTPUT_FILE}")


def log_failed_url(url, error_message):
    """Log failed URLs to a separate file"""
    with open(FAILED_URLS_FILE, "a", encoding="utf-8") as f:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"{timestamp}\t{url}\t{error_message}\n")


def clean_text(text):
    """Clean extracted text"""
    if not text:
        return ""
    text = " ".join(text.split())
    return text


# ======= MAIN SCRAPER =======
def main(resume=False, start_index=None):
    logger.info("Starting content extraction process with checkpoint system")

    # Initialize checkpoint manager
    checkpoint_manager = CheckpointManager()

    # Setup signal handlers for graceful exit
    setup_signal_handlers(checkpoint_manager)

    # Load existing progress if resuming
    if resume:
        checkpoint_manager.load_checkpoint()
        checkpoint_manager.load_processed_urls()

    # Override start index if provided
    if start_index is not None:
        checkpoint_manager.current_index = start_index
        logger.info(f"Starting from specified index: {start_index}")

    # Load URLs
    try:
        with open(INPUT_FILE, "r") as f:
            url_list = [line.strip() for line in f if line.strip()]
        logger.info(f"Loaded {len(url_list)} URLs from {INPUT_FILE}")
    except Exception as e:
        logger.error(f"Failed to load URLs from {INPUT_FILE}: {e}")
        return

    # Create session
    session = create_robust_session()

    # Process URLs starting from checkpoint
    entries_batch = []
    batch_size = 25
    save_interval = 10  # Save checkpoint every 10 URLs

    for i in range(checkpoint_manager.current_index, len(url_list)):
        url = url_list[i]

        # Skip if already processed
        if checkpoint_manager.is_url_processed(url):
            logger.info(f"Skipping already processed URL: {url}")
            checkpoint_manager.current_index = i + 1
            continue

        progress = checkpoint_manager.get_progress_report(len(url_list))
        logger.info(f"Processing URL {i + 1}/{len(url_list)} ({progress['success_rate']:.1f}% success): {url}")

        try:
            # Random delay
            delay = random.uniform(1.0, 2.5)
            time.sleep(delay)

            # Fetch the page
            response = safe_request(session, url)

            if response is None:
                checkpoint_manager.update_statistics(success=False)
                log_failed_url(url, "Failed to fetch after multiple attempts")
                checkpoint_manager.mark_url_processed(url)
                continue

            # Parse HTML
            soup = BeautifulSoup(response.text, "html.parser")

            # Extract text
            html_texts = []
            for element_type in ['p', 'li', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'td', 'th', 'div']:
                for el in soup.find_all(element_type):
                    text = el.get_text(strip=True)
                    if text and len(text) > 10:
                        html_texts.append(text)

            # Save HTML content
            if html_texts:
                entries_batch.append({
                    "url": url,
                    "content": html_texts,
                    "type": "html",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                checkpoint_manager.update_statistics(success=True)

            # Process PDFs (limit to 3 per page)
            pdf_links = []
            for link in soup.find_all("a", href=True):
                file_url = urljoin(url, link['href'])
                if file_url.lower().endswith('.pdf'):
                    pdf_links.append(file_url)

            for pdf_url in pdf_links[:3]:
                try:
                    parsed_url = urlparse(pdf_url)
                    path_parts = parsed_url.path.split('/')
                    filename = path_parts[-1] if path_parts[-1] else f"file_{abs(hash(pdf_url))}.pdf"
                    filepath = BASE_DIR / filename

                    if filepath.exists():
                        logger.debug(f"PDF already exists: {filename}")
                        continue

                    if download_file(session, pdf_url, filepath):
                        text = extract_text_from_pdf(filepath)

                        if text and len(text) > 50:
                            entries_batch.append({
                                "url": pdf_url,
                                "content": [clean_text(text)],
                                "source_page": url,
                                "type": "pdf",
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                            })

                except Exception as e:
                    logger.error(f"Error processing PDF {pdf_url}: {e}")

            # Mark URL as processed
            checkpoint_manager.mark_url_processed(url)

            # Save batches
            if len(entries_batch) >= batch_size:
                save_entries_batch(entries_batch)
                entries_batch = []

            # Save checkpoint periodically
            if (i + 1) % save_interval == 0:
                checkpoint_manager.save_checkpoint(i + 1)
                progress = checkpoint_manager.get_progress_report(len(url_list))
                logger.info(
                    f"Progress checkpoint: {progress['successful']} successful, {progress['failed']} failed, {progress['remaining_urls']} remaining")

        except Exception as e:
            checkpoint_manager.update_statistics(success=False)
            logger.error(f"Unexpected error processing {url}: {e}")
            log_failed_url(url, str(e))
            checkpoint_manager.mark_url_processed(url)

    # Save any remaining entries
    if entries_batch:
        save_entries_batch(entries_batch)

    # Final checkpoint save
    checkpoint_manager.save_checkpoint(len(url_list))

    # Final statistics
    final_progress = checkpoint_manager.get_progress_report(len(url_list))
    logger.info(f"Content extraction completed!")
    logger.info(f"Successfully processed: {final_progress['successful']}")
    logger.info(f"Failed: {final_progress['failed']}")
    logger.info(f"Success rate: {final_progress['success_rate']:.1f}%")
    logger.info(f"Total time: {final_progress['elapsed_time']:.1f} seconds")
    logger.info(f"All content saved to: {OUTPUT_FILE}")


# ======= COMMAND LINE INTERFACE =======
def parse_arguments():
    parser = argparse.ArgumentParser(description="OVGU Content Extractor with Resume Capability")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint")
    parser.add_argument("--start-from", type=int, metavar="INDEX",
                        help="Start processing from specific URL index")
    parser.add_argument("--reset", action="store_true",
                        help="Reset all checkpoints and start fresh")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    # Handle reset option
    if args.reset:
        files_to_remove = [CHECKPOINT_FILE, PROCESSED_URLS_FILE]
        for file_path in files_to_remove:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"Removed {file_path}")
        logger.info("All checkpoints reset. Starting fresh.")

    try:
        main(resume=args.resume, start_index=args.start_from)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)