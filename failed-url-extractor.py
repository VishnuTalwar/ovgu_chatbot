import requests
from bs4 import BeautifulSoup
import os
import json
from urllib.parse import urljoin, urlparse, quote, unquote
import logging
from pathlib import Path
import time
import random
import re
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
from requests.exceptions import RequestException, Timeout, ConnectionError

# Configuration
FAILED_URLS_FILE = "failed_urls.txt"
OUTPUT_FILE = "ovgu_content.jsonl"  # Single output file for all recovered content
LOG_FILE = "url_recovery.log"

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class URLRecoveryTool:
    def __init__(self):
        self.session = self.create_session()
        self.recovered_count = 0
        self.wayback_count = 0
        self.still_failed = []

    def create_session(self):
        """Create a robust requests session"""
        session = requests.Session()

        retries = Retry(
            total=3,
            backoff_factor=1.0,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"]
        )

        adapter = HTTPAdapter(max_retries=retries)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9,de;q=0.8',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive'
        })

        return session

    def fix_malformed_urls(self, url):
        """Generate multiple URL variants to try"""
        variants = [url]  # Always try original first

        # Remove embedded domains
        if '/www.google.de/maps' in url:
            variants.append("https://www.google.de/maps")

        if '/www.ovgu.de/' in url and url.count('ovgu.de') > 1:
            # Extract the main domain part
            parts = url.split('/')
            clean_parts = []
            found_ovgu = False

            for part in parts:
                if 'ovgu.de' in part and not found_ovgu:
                    clean_parts.append(part)
                    found_ovgu = True
                elif not 'ovgu.de' in part:
                    clean_parts.append(part)

            if len(clean_parts) >= 3:
                variants.append('/'.join(clean_parts))

        # For page ID URLs, try different patterns
        if '/-p-' in url:
            page_id = re.search(r'/-p-(\d+)', url).group(1) if re.search(r'/-p-(\d+)', url) else None
            if page_id:
                base_url = url.split('/-p-')[0]
                variants.extend([
                    f"{base_url}/page/{page_id}",
                    f"{base_url}?page={page_id}",
                    f"{base_url}?id={page_id}",
                    f"{base_url}/{page_id}",
                    f"{base_url}.html?id={page_id}"
                ])

        # Try removing trailing extensions and adding .html
        if not url.endswith(('.html', '.php', '.aspx', '/')):
            variants.append(f"{url}.html")
            variants.append(f"{url}/")

        # URL decode if necessary
        if '%' in url:
            variants.append(unquote(url))

        return list(dict.fromkeys(variants))  # Remove duplicates while preserving order

    def try_sitemap_search(self, failed_url):
        """Try to find the URL in sitemap"""
        try:
            sitemap_urls = [
                "https://www.ovgu.de/sitemap.xml",
                "https://www.ovgu.de/sitemap_index.xml",
                "https://www.ovgu.de/robots.txt"
            ]

            for sitemap_url in sitemap_urls:
                try:
                    response = self.session.get(sitemap_url, timeout=10)
                    if response.status_code == 200:
                        # Look for similar URLs
                        if '/-p-' in failed_url:
                            page_id = re.search(r'/-p-(\d+)', failed_url).group(1)
                            if page_id in response.text:
                                # Extract potential matches
                                matches = re.findall(f'<loc>([^<]*{page_id}[^<]*)</loc>', response.text)
                                if matches:
                                    return matches[0]
                except:
                    continue

        except Exception as e:
            logger.debug(f"Sitemap search failed: {e}")

        return None

    def search_ovgu_site(self, failed_url):
        """Search the OVGU site for similar content"""
        try:
            # Extract keywords from the failed URL
            keywords = []
            path_parts = urlparse(failed_url).path.split('/')

            for part in path_parts:
                if part and not part.startswith('-p-') and len(part) > 2:
                    # Clean up part
                    clean_part = re.sub(r'[^a-zA-Z0-9\s]', ' ', part)
                    keywords.extend(clean_part.split())

            if keywords:
                search_query = ' '.join(keywords[:3])  # Use first 3 keywords
                search_url = f"https://www.ovgu.de/en/search.html?q={quote(search_query)}"

                response = self.session.get(search_url, timeout=15)
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, 'html.parser')

                    # Look for search results
                    for link in soup.find_all('a', href=True):
                        href = link.get('href')
                        if href and 'ovgu.de' in href:
                            full_url = urljoin(search_url, href)
                            # Check if this might be our content
                            if any(keyword.lower() in full_url.lower() for keyword in keywords):
                                return full_url

        except Exception as e:
            logger.debug(f"Site search failed: {e}")

        return None

    def try_wayback_machine(self, url):
        """Try to get content from Wayback Machine"""
        try:
            # Check if URL is available in Wayback Machine
            availability_url = f"http://archive.org/wayback/available?url={quote(url)}"
            response = self.session.get(availability_url, timeout=10)

            if response.status_code == 200:
                data = response.json()
                if data.get('archived_snapshots', {}).get('closest', {}).get('available'):
                    wayback_url = data['archived_snapshots']['closest']['url']

                    # Get content from Wayback Machine
                    wayback_response = self.session.get(wayback_url, timeout=15)
                    if wayback_response.status_code == 200:
                        return wayback_response.text, wayback_url

        except Exception as e:
            logger.debug(f"Wayback Machine failed for {url}: {e}")

        return None, None

    def extract_content(self, html_content, url):
        """Extract meaningful content from HTML"""
        try:
            soup = BeautifulSoup(html_content, 'html.parser')

            # Remove script and style elements
            for script in soup(["script", "style", "nav", "header", "footer"]):
                script.decompose()

            # Extract text from various elements
            content_elements = []

            for element_type in ['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'li', 'td', 'th', 'div']:
                for el in soup.find_all(element_type):
                    text = el.get_text(strip=True)
                    if text and len(text) > 10:
                        content_elements.append(text)

            return content_elements

        except Exception as e:
            logger.error(f"Content extraction failed for {url}: {e}")
            return []

    def save_recovered_content(self, url, content, source_method, original_url=None):
        """Save recovered content to the main ovgu_content.jsonl file"""
        entry = {
            "url": url,
            "original_failed_url": original_url if original_url != url else None,
            "content": content,
            "recovery_method": source_method,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "html",
            "source": "url_recovery_tool"
        }

        try:
            with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

            if source_method == "wayback_machine":
                self.wayback_count += 1
            else:
                self.recovered_count += 1

            logger.info(f"✅ Saved content to {OUTPUT_FILE} from {url} via {source_method}")
            return True

        except Exception as e:
            logger.error(f"Failed to save content: {e}")
            return False

    def process_single_url(self, failed_url):
        """Process a single failed URL with multiple recovery strategies"""
        logger.info(f"Processing: {failed_url}")

        # Strategy 1: Try URL variants
        variants = self.fix_malformed_urls(failed_url)

        for variant in variants:
            try:
                logger.debug(f"Trying variant: {variant}")
                response = self.session.get(variant, timeout=15, allow_redirects=True)

                if response.status_code == 200:
                    content = self.extract_content(response.text, variant)
                    if content:
                        self.save_recovered_content(variant, content, "url_variant", failed_url)
                        return True

            except Exception as e:
                logger.debug(f"Variant {variant} failed: {e}")
                continue

        # Strategy 2: Search in sitemap
        sitemap_url = self.try_sitemap_search(failed_url)
        if sitemap_url:
            try:
                response = self.session.get(sitemap_url, timeout=15)
                if response.status_code == 200:
                    content = self.extract_content(response.text, sitemap_url)
                    if content:
                        self.save_recovered_content(sitemap_url, content, "sitemap_search", failed_url)
                        return True
            except Exception as e:
                logger.debug(f"Sitemap URL {sitemap_url} failed: {e}")

        # Strategy 3: Site search
        search_result = self.search_ovgu_site(failed_url)
        if search_result:
            try:
                response = self.session.get(search_result, timeout=15)
                if response.status_code == 200:
                    content = self.extract_content(response.text, search_result)
                    if content:
                        self.save_recovered_content(search_result, content, "site_search", failed_url)
                        return True
            except Exception as e:
                logger.debug(f"Search result {search_result} failed: {e}")

        # Strategy 4: Wayback Machine
        wayback_content, wayback_url = self.try_wayback_machine(failed_url)
        if wayback_content:
            content = self.extract_content(wayback_content, failed_url)
            if content:
                self.save_recovered_content(wayback_url, content, "wayback_machine", failed_url)
                return True

        # If all strategies fail
        self.still_failed.append(failed_url)
        logger.warning(f"❌ All recovery strategies failed for: {failed_url}")
        return False

    def load_failed_urls(self):
        """Load failed URLs from file"""
        failed_urls = []
        try:
            with open(FAILED_URLS_FILE, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        url = parts[1]
                        failed_urls.append(url)

            logger.info(f"Loaded {len(failed_urls)} failed URLs")
            return failed_urls

        except FileNotFoundError:
            logger.error(f"Failed URLs file not found: {FAILED_URLS_FILE}")
            return []

    def run_recovery(self):
        """Main recovery process"""
        logger.info("Starting enhanced URL recovery process")

        failed_urls = self.load_failed_urls()
        if not failed_urls:
            return

        logger.info(f"Processing {len(failed_urls)} failed URLs")

        for i, url in enumerate(failed_urls):
            logger.info(f"Progress: {i + 1}/{len(failed_urls)}")

            success = self.process_single_url(url)

            # Add delay between requests
            if i < len(failed_urls) - 1:
                delay = random.uniform(2.0, 4.0)
                time.sleep(delay)

        # Final report
        logger.info("=" * 60)
        logger.info("URL RECOVERY COMPLETED")
        logger.info(f"Total URLs processed: {len(failed_urls)}")
        logger.info(f"Successfully recovered: {self.recovered_count}")
        logger.info(f"Recovered via Wayback Machine: {self.wayback_count}")
        logger.info(f"Still failed: {len(self.still_failed)}")
        logger.info(f"Success rate: {((self.recovered_count + self.wayback_count) / len(failed_urls) * 100):.1f}%")
        logger.info(f"All recovered content appended to: {OUTPUT_FILE}")

        if self.still_failed:
            logger.info("Still failed URLs:")
            for url in self.still_failed:
                logger.info(f"  - {url}")

        logger.info("=" * 60)


if __name__ == "__main__":
    recovery_tool = URLRecoveryTool()
    try:
        recovery_tool.run_recovery()
    except KeyboardInterrupt:
        logger.info("Process interrupted by user")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")