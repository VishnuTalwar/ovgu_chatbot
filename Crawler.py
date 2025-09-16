from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from urllib.parse import urljoin, urlparse, urlunparse
import time
import random
import os
import logging
import json
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import argparse
import signal
import sys
from webdriver_manager.chrome import ChromeDriverManager


# ----------- CONFIGURATION -----------
class Config:
    BASE_URL = "https://www.ovgu.de/en/"
    DOMAIN = "www.ovgu.de"
    MAX_PAGES = 500  # optional limit to avoid over-crawling
    MIN_DELAY = 1.0  # minimum seconds between pages
    MAX_DELAY = 2.0  # maximum seconds between pages
    OUTPUT_DIR = Path("./crawl_data")
    LINKS_FILE = "ovgu_links.txt"
    LOG_FILE = "crawler_log.txt"
    CHECKPOINT_FILE = "crawler_checkpoint.json"
    CHECKPOINT_INTERVAL = 50  # Save checkpoint every N pages


# ----------- ARGUMENT PARSING -----------
def parse_arguments():
    parser = argparse.ArgumentParser(description="OVGU Web Crawler")
    parser.add_argument("--max-pages", type=int, default=Config.MAX_PAGES,
                        help=f"Maximum number of pages to crawl (default: {Config.MAX_PAGES})")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last checkpoint if available")
    return parser.parse_args()


# ----------- SETUP -----------
def setup_logging():
    Config.OUTPUT_DIR.mkdir(exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(Config.OUTPUT_DIR / Config.LOG_FILE),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def setup_webdriver():
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1920,1080")
    options.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")

    # Use webdriver_manager to handle driver installation
    service = Service(ChromeDriverManager().install())

    try:
        driver = webdriver.Chrome(service=service, options=options)
        return driver
    except Exception as e:
        logger.error(f"Failed to initialize Chrome driver: {e}")
        sys.exit(1)


# ----------- URL NORMALIZATION -----------
def normalize_url(href):
    """Normalize URL by removing query parameters, fragments, and trailing slashes"""
    if not href:
        return None

    try:
        parsed = urlparse(href)
        # Remove query and fragment, remove trailing slash
        normalized = urlunparse((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), '', '', ''))
        return normalized
    except Exception:
        return None


# ----------- CHECKPOINT MANAGEMENT -----------
def load_checkpoint():
    checkpoint_path = Config.OUTPUT_DIR / Config.CHECKPOINT_FILE
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, 'r') as f:
                checkpoint = json.load(f)
                logger.info(
                    f"Loaded checkpoint: {len(checkpoint['visited'])} pages visited, {len(checkpoint['to_visit'])} pages in queue")
                return checkpoint
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")

    return {"visited": [], "to_visit": [Config.BASE_URL], "collected_links": []}


def save_checkpoint(visited, to_visit, collected_links):
    checkpoint_path = Config.OUTPUT_DIR / Config.CHECKPOINT_FILE
    try:
        with open(checkpoint_path, 'w') as f:
            json.dump({
                "visited": list(visited),
                "to_visit": list(to_visit),
                "collected_links": list(collected_links),
                "timestamp": datetime.now().isoformat()
            }, f)
        logger.info(f"Checkpoint saved: {len(visited)} pages visited, {len(to_visit)} pages in queue")
    except Exception as e:
        logger.error(f"Failed to save checkpoint: {e}")


# ----------- SIGNAL HANDLING -----------
def setup_signal_handlers(save_func):
    def signal_handler(sig, frame):
        logger.info("Received interrupt signal. Saving checkpoint and exiting...")
        save_func()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


# ----------- MAIN CRAWL FUNCTION -----------
def crawl(max_pages, resume=False):
    driver = setup_webdriver()

    # Initialize or load state
    if resume:
        checkpoint = load_checkpoint()
        visited = set(checkpoint["visited"])
        to_visit = checkpoint["to_visit"]
        collected_links = set(checkpoint["collected_links"])
        logger.info(f"Resuming crawl from checkpoint with {len(visited)} visited pages")
    else:
        visited = set()
        to_visit = [Config.BASE_URL]
        collected_links = set()
        logger.info("Starting new crawl")

    # Setup signal handler for graceful exit
    setup_signal_handlers(lambda: save_checkpoint(visited, to_visit, collected_links))

    # Progress bar
    pbar = tqdm(total=max_pages, initial=len(visited), desc="🌐 Crawling pages")

    try:
        while to_visit and len(visited) < max_pages:
            url = to_visit.pop(0)
            normalized_url = normalize_url(url)

            if not normalized_url or normalized_url in visited:
                continue

            try:
                # Visit the page
                driver.get(url)

                # Random delay to be polite to the server
                delay = random.uniform(Config.MIN_DELAY, Config.MAX_DELAY)
                time.sleep(delay)

                # Mark as visited
                visited.add(normalized_url)
                collected_links.add(normalized_url)

                # Update progress
                pbar.update(1)

                # Find links
                elements = driver.find_elements(By.TAG_NAME, "a")
                new_links_found = 0

                for elem in elements:
                    try:
                        href = elem.get_attribute("href")
                        if not href:
                            continue

                        parsed = urlparse(href)

                        # Only process links in the same domain and English pages
                        if Config.DOMAIN in parsed.netloc and "/en/" in parsed.path:
                            full_url = parsed.scheme + "://" + parsed.netloc + parsed.path
                            clean_url = normalize_url(full_url)

                            if clean_url and clean_url not in visited and clean_url not in to_visit:
                                to_visit.append(clean_url)
                                collected_links.add(clean_url)
                                new_links_found += 1
                    except Exception as e:
                        logger.debug(f"Error processing link: {e}")

                # Log progress periodically
                if len(visited) % 10 == 0:
                    logger.info(f"Progress: {len(visited)}/{max_pages} pages crawled, {len(to_visit)} in queue")

                # Save checkpoint periodically
                if len(visited) % Config.CHECKPOINT_INTERVAL == 0:
                    save_checkpoint(visited, to_visit, collected_links)

            except Exception as e:
                logger.error(f"Failed to process {url}: {e}")

    except Exception as e:
        logger.error(f"Crawl process failed: {e}")
    finally:
        # Final save
        save_checkpoint(visited, to_visit, collected_links)

        # Save results to file
        links_file = Config.OUTPUT_DIR / Config.LINKS_FILE
        with open(links_file, "w") as f:
            for link in sorted(collected_links):
                f.write(link + "\n")

        # Cleanup
        driver.quit()
        pbar.close()

        logger.info(f"Crawl completed. Total unique pages collected: {len(collected_links)}")
        logger.info(f"Results saved to: {links_file}")


# ----------- MAIN ENTRY POINT -----------
if __name__ == "__main__":
    args = parse_arguments()
    logger = setup_logging()

    logger.info(f"OVGU Crawler starting with max_pages={args.max_pages}, resume={args.resume}")

    try:
        crawl(args.max_pages, args.resume)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)