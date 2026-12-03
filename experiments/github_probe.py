import json
from urllib.request import Request, urlopen

url = "https://api.github.com/repos/python/cpython"
request = Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "Meridian-Desk"})
with urlopen(request, timeout=10) as response:
    repo = json.load(response)

print({
    "name": repo["full_name"],
    "stars": repo["stargazers_count"],
    "open_issues": repo["open_issues_count"],
    "default_branch": repo["default_branch"],
})
