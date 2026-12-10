import pytest

from app.services.github_url import InvalidRepoURLError, parse_github_url


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/octocat/Hello-World",
        "https://github.com/octocat/Hello-World.git",
        "https://github.com/octocat/Hello-World/",
        "https://www.github.com/octocat/Hello-World",
        "http://github.com/octocat/Hello-World",
        "  https://github.com/octocat/Hello-World  ",
        "https://github.com/octocat/Hello-World/tree/master/src",
    ],
)
def test_valid_urls(url):
    assert parse_github_url(url) == ("octocat", "Hello-World")


@pytest.mark.parametrize(
    "url",
    [
        "",
        "   ",
        "not a url",
        "github.com/octocat/Hello-World",
        "ftp://github.com/octocat/Hello-World",
        "https://gitlab.com/octocat/Hello-World",
        "https://github.com.evil.com/octocat/Hello-World",
        "https://user@github.com/octocat/Hello-World",
        "https://github.com:8080/octocat/Hello-World",
        "https://github.com/octocat",
        "https://github.com/",
        "https://github.com/-bad/Hello-World",
        "https://github.com/octocat/..",
        "https://github.com/octocat/bad repo",
    ],
)
def test_invalid_urls(url):
    with pytest.raises(InvalidRepoURLError):
        parse_github_url(url)
