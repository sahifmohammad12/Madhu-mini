"""One process owns the models and short-lived report cache."""

import os

bind = f"0.0.0.0:{int(os.getenv('PORT', '5000'))}"
workers = 1
worker_class = "gthread"
threads = 4
timeout = 240
graceful_timeout = 240
keepalive = 5
accesslog = "-"
errorlog = "-"
# Exclude paths, query strings, headers and client addresses. Report URLs carry
# a private bearer token, and filenames can contain sensitive information.
access_log_format = "%(t)s %(m)s %(s)s %(b)s %(L)ss"
limit_request_line = 2048
limit_request_fields = 50
limit_request_field_size = 4096
