from playwright.sync_api import sync_playwright
import json
import os

START_URL = "https://dibd-bhashini.gitbook.io/bhashini-apis"

visited = set()
documents = []

print("Script started")
def extract_content(page):
    js_code = """
    () => {
        const container = document.querySelector('main') || document.querySelector('article') || document.body;
        
        function walk(node) {
            if (!node) return "";
            
            if (node.nodeType === 3) {
                return node.textContent;
            }
            
            if (node.nodeType !== 1) return "";
            
            const tag = node.tagName.toLowerCase();
            
            if (['script', 'style', 'svg', 'nav', 'header', 'footer', 'button', 'iframe', 'aside'].includes(tag)) {
                return "";
            }
            
            if (tag === 'pre') {
                return "\\n```\\n" + node.textContent.trim() + "\\n```\\n";
            }
            
            if (tag === 'table') {
                let tableStr = "\\n";
                node.querySelectorAll('tr').forEach(tr => {
                    let row = [];
                    tr.querySelectorAll('td, th').forEach(td => row.push(td.textContent.trim().replace(/\\n/g, " ")));
                    tableStr += "| " + row.join(" | ") + " |\\n";
                });
                return tableStr + "\\n";
            }
            
            let childText = "";
            node.childNodes.forEach(child => {
                childText += walk(child);
            });
            
            if (tag.match(/^h[1-6]$/)) {
                return "\\n" + '#'.repeat(parseInt(tag[1])) + " " + childText.trim() + "\\n";
            }
            if (tag === 'p' || tag === 'div' || tag === 'section') {
                let t = childText.trim();
                return t ? "\\n" + t + "\\n" : "";
            }
            if (tag === 'li') {
                return "\\n- " + childText.trim() + "\\n";
            }
            
            return childText;
        }
        
        let raw = walk(container);
        raw = raw.replace(/\\n\\s*\\n/g, '\\n\\n');
        return raw.trim();
    }
    """
    return page.evaluate(js_code)

def crawl(page, url):
    if url in visited:
        return

    visited.add(url)

    try:
        page.goto(url, wait_until="networkidle", timeout=60000)
        page.wait_for_timeout(5000) # Give React time to render dynamic content
        try:
            page.wait_for_selector('main, article', timeout=10000)
        except Exception as e:
            pass # Continue even if main/article not found

        title = page.title()
        content = extract_content(page)

        documents.append({
            "url": url,
            "title": title,
            "content": content
        })

        print(f"Scraped: {url}")

        links = page.locator("a").evaluate_all(
            "elements => elements.map(e => e.href)"
        )

        for link in links:
            clean_link = link.split('#')[0]
            if (
                clean_link.startswith(START_URL)
                and clean_link not in visited
            ):
                crawl(page, clean_link)

    except Exception as e:
        print(f"Error scraping {url}: {e}")

def save_documents():
    os.makedirs("raw_docs_v2", exist_ok=True)

    total_chars = 0
    total_words = 0

    for i, doc in enumerate(documents):
        filename = f"raw_docs_v2/page_{i+1}.txt"
        
        total_chars += len(doc['content'])
        total_words += len(doc['content'].split())

        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"TITLE: {doc['title']}\n")
            f.write(f"URL: {doc['url']}\n\n")
            f.write(doc["content"])

    with open("raw_bhashini_docs_v2.json", "w", encoding="utf-8") as f:
        json.dump(documents, f, ensure_ascii=False, indent=2)

    print(f"\n--- Scraping Summary ---")
    print(f"Pages Scraped: {len(documents)}")
    print(f"Total Characters: {total_chars}")
    print(f"Total Words: {total_words}")
    print("Saved to:")
    print("- raw_bhashini_docs_v2.json")
    print("- raw_docs_v2/ folder")

def main():
    print("main")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)

        page = browser.new_page()

        crawl(page, START_URL)

        browser.close()

    save_documents()

if __name__ == "__main__":
    main()