# arXiv TeX source collection

The [manifest](source-manifest.tsv) records each source request, result, archive name, size, SHA-256 and number of TeX members. Bundles are the original submission bytes from the listed arXiv source URL. The review's local checkout holds the archives. Git tracks the manifest and leaves the third-party bundles local.

Source retrieval uses a single sequential queue with a 21-second pause after each completed request. The manifest uses UTC. Fetching the paper's metadata or HTML full text for literature screening uses a separate research path. Archive validation lists members without extracting or running the submissions.
