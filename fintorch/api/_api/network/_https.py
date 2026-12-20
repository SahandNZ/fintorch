from abc import abstractmethod
from typing import Dict, Tuple
from urllib import parse
import os
import time

import requests
from requests import Response

from ._protocol import Protocol


class Https(Protocol):
    def __init__(self, base_url: str, proxies: Dict[str, str]):
        super().__init__(base_url=base_url, proxies=proxies)

    @abstractmethod
    def sign(self, method: str, endpoint: str, params: Dict, timestamp: int) -> str:
        raise NotImplementedError()

    @abstractmethod
    def prepare(
        self, method: str, endpoint: str, params: Dict, sign: bool
    ) -> Tuple[Dict, Dict, Dict]:
        raise NotImplementedError()

    @abstractmethod
    def parse(self, response: Response):
        raise NotImplementedError()

    def __request(self, method: str, endpoint: str, params: Dict, sign: bool):
        url = parse.urljoin(self._base_url, endpoint)
        headers, params, body = self.prepare(method, endpoint, params, sign)
        timeout = (
            float(os.getenv("FINTORCH_CONNECT_TIMEOUT", "5")),
            float(os.getenv("FINTORCH_READ_TIMEOUT", "30")),
        )
        attempts = 3 if method == "GET" and not sign else 1
        for attempt in range(attempts):
            try:
                response = requests.request(
                    method=method,
                    url=url,
                    headers=headers,
                    params=params,
                    proxies=self._proxies,
                    timeout=timeout,
                    **body,
                )
            except requests.exceptions.SSLError:
                raise
            except (requests.ConnectionError, requests.Timeout):
                if attempt == attempts - 1:
                    raise
                time.sleep(0.25 * (2**attempt))
                continue
            if response.status_code not in (502, 503, 504) or attempt == attempts - 1:
                break
            response.close()
            time.sleep(0.25 * (2**attempt))
        try:
            return self.parse(response)
        finally:
            response.close()

    def get(self, endpoint: str, params: Dict = None, sign: bool = False):
        return self.__request(method="GET", endpoint=endpoint, params=params, sign=sign)

    def post(self, endpoint: str, params: Dict = None, sign: bool = False):
        return self.__request(
            method="POST", endpoint=endpoint, params=params, sign=sign
        )

    def delete(self, endpoint: str, params: Dict = None, sign: bool = False):
        return self.__request(
            method="DELETE", endpoint=endpoint, params=params, sign=sign
        )
