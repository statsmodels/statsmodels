"""
Retry the downloads of the documentation build while a server is busy.

The pages and notebooks download data from raw.githubusercontent.com, which
at times answers "503 Backend.max_conn reached". After running this file, every
urlopen call of the process waits and tries again, also those of pandas.
"""

import time
import urllib.request

RETRIES = 5


class RetryHandler(urllib.request.BaseHandler):
    def http_error_503(self, req, fp, code, msg, hdrs):
        retry = getattr(req, "retry", 0)
        if retry == RETRIES:
            # urllib raises the HTTPError
            return None
        fp.close()
        req.retry = retry + 1
        time.sleep(2**retry)
        return self.parent.open(req, timeout=req.timeout)

    http_error_429 = http_error_502 = http_error_504 = http_error_503


urllib.request.install_opener(urllib.request.build_opener(RetryHandler))
