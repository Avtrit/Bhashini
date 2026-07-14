import json

# Check parent_docs quality
with open('parent_docs.json', 'r', encoding='utf-8') as f:
    parents = json.load(f)

print(f'Total parent chunks: {len(parents)}')
lengths = [len(v['page_content']) for v in parents.values()]
print(f'Avg parent length: {sum(lengths)/len(lengths):.0f} chars')
print(f'Min: {min(lengths)}, Max: {max(lengths)}')
print(f'Under 100 chars: {sum(1 for l in lengths if l < 100)}')
print(f'Under 50 chars: {sum(1 for l in lengths if l < 50)}')

# Show a few short ones
print('\n--- Shortest 5 parent chunks ---')
sorted_parents = sorted(parents.items(), key=lambda x: len(x[1]['page_content']))
for pid, pdata in sorted_parents[:5]:
    content = pdata['page_content']
    print(f'  [{len(content)} chars] {content[:120]}...')

# Show topics
topics = set()
for v in parents.values():
    topics.add(v['metadata'].get('topic', 'Unknown'))
print(f'\nTopics found: {topics}')

# Check scraped docs too
print('\n\n=== SCRAPED DOCS CHECK ===')
with open('bhashini_docs.json', 'r', encoding='utf-8') as f:
    docs = json.load(f)
print(f'Total scraped pages: {len(docs)}')
for i, d in enumerate(docs[:5]):
    url = d.get('url', 'unknown')
    content = d.get('content', d.get('text', ''))
    print(f'  Page {i+1}: {url} ({len(content)} chars)')

# Check segments
import os
seg_path = os.path.join('docs', 'bhashini_segments.json')
if os.path.exists(seg_path):
    with open(seg_path, 'r', encoding='utf-8') as f:
        segs = json.load(f)
    print(f'\nTotal segments: {len(segs)}')
    seg_lengths = [len(s['text']) for s in segs]
    print(f'Avg segment length: {sum(seg_lengths)/len(seg_lengths):.0f} chars')
else:
    print(f'\n{seg_path} not found')
