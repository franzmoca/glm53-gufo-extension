# Changelog

Notable user-facing changes are recorded here. Versions follow `version` in
[extension.json](extension.json).

## Unreleased

### Fixed

* **reasoning effort:** requests with no effort or `medium` render `High`, and
  `minimal` renders `Low`. All three rendered `Max`, the most expensive
  effort. To keep the old behavior, send `max`
  ([#2](https://github.com/franzmoca/glm53-gufo-extension/pull/2)).
