import socket
import time
import logging
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


class LabVIEWClient:
    """
    TCP/IP client that connects to a LabVIEW server, sends test commands
    using a structured frame protocol, and receives results.

    Frame protocol
    --------------
    Outgoing : <field1#field2#...#fieldN>
    Incoming : ACK  -> frame acknowledged, waiting for test to run
               PASS -> test passed
               FAIL -> test failed
               DONE -> all tests finished
               <value> -> numeric or string result

    Parameters
    ----------
    host : str
        LabVIEW server IP address.
    port : int
        LabVIEW server port.
    rx_timeout : float
        Seconds to wait for a response (default 30 min).
    ack_timeout : float
        Seconds to wait for ACK after sending a frame.
    max_retries : int
        Number of send retries before raising an error.
    retry_delay : float
        Seconds between retries.
    encoding : str
        String encoding used for socket communication.
    """

    FRAME_START = "<"
    FRAME_END = ">"
    FIELD_SEP = "#"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5000,
        rx_timeout: float = 1800.0,   # 30 minutes
        ack_timeout: float = 5.0,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        encoding: str = "utf-8",
    ) -> None:
        self.host = host
        self.port = port
        self.rx_timeout = rx_timeout
        self.ack_timeout = ack_timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.encoding = encoding

        self._sock: Optional[socket.socket] = None
        self._buffer: str = ""

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Open the TCP connection to the LabVIEW server."""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.connect((self.host, self.port))
        logger.info("Connected to LabVIEW server at %s:%d", self.host, self.port)

    def disconnect(self) -> None:
        """Close the TCP connection."""
        if self._sock:
            self._sock.close()
            self._sock = None
            logger.info("Disconnected from LabVIEW server.")

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.disconnect()

    # ------------------------------------------------------------------
    # Frame building / parsing
    # ------------------------------------------------------------------

    @classmethod
    def build_frame(cls, *fields: str) -> str:
        """
        Build a protocol frame from an arbitrary number of fields.

        Example
        -------
        build_frame("Noffz", "generate", "A2B", "1000", "48000", "0.1", "audio")
        -> "<Noffz#generate#A2B#1000#48000#0.1#audio>"
        """
        if not fields:
            raise ValueError("At least one field is required to build a frame.")
        payload = cls.FIELD_SEP.join(str(f) for f in fields)
        return f"{cls.FRAME_START}{payload}{cls.FRAME_END}"

    @classmethod
    def parse_frame(cls, raw: str) -> list[str]:
        """
        Parse a received frame and return a list of fields.

        Raises ValueError if the frame delimiters are missing.
        """
        raw = raw.strip()
        if not (raw.startswith(cls.FRAME_START) and raw.endswith(cls.FRAME_END)):
            raise ValueError(f"Invalid frame format: '{raw}'")
        payload = raw[len(cls.FRAME_START): -len(cls.FRAME_END)]
        return payload.split(cls.FIELD_SEP)

    # ------------------------------------------------------------------
    # Low-level I/O
    # ------------------------------------------------------------------

    def _send_raw(self, data: str) -> None:
        if self._sock is None:
            raise RuntimeError("Not connected. Call connect() first.")
        self._sock.sendall(data.encode(self.encoding))
        logger.debug("Sent: %s", data)

    def _recv_frame(self, timeout: float) -> str:
        """
        Read from the socket until a complete frame (<...>) is found,
        respecting the given timeout.

        Returns the raw frame string including delimiters.
        """
        if self._sock is None:
            raise RuntimeError("Not connected.")

        self._sock.settimeout(timeout)
        deadline = time.monotonic() + timeout

        while True:
            # Check buffer for a complete frame
            start = self._buffer.find(self.FRAME_START)
            end = self._buffer.find(self.FRAME_END)
            if start != -1 and end != -1 and end > start:
                frame = self._buffer[start: end + len(self.FRAME_END)]
                self._buffer = self._buffer[end + len(self.FRAME_END):]
                logger.debug("Received frame: %s", frame)
                return frame

            # Also handle plain responses without delimiters (ACK, PASS, FAIL, DONE)
            for keyword in ("ACK", "PASS", "FAIL", "DONE"):
                idx = self._buffer.find(keyword)
                if idx != -1:
                    response = keyword
                    self._buffer = self._buffer[idx + len(keyword):]
                    logger.debug("Received keyword: %s", response)
                    return response

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"No complete frame received within {timeout:.1f} s."
                )

            try:
                chunk = self._sock.recv(4096).decode(self.encoding)
            except socket.timeout:
                raise TimeoutError(
                    f"Socket timed out waiting for frame after {timeout:.1f} s."
                )

            if not chunk:
                raise ConnectionError("Connection closed by LabVIEW server.")

            self._buffer += chunk

    # ------------------------------------------------------------------
    # High-level API
    # ------------------------------------------------------------------

    def send_command(self, *fields: str) -> str:
        """
        Build a frame, send it to LabVIEW, and wait for ACK.
        Retries up to `max_retries` times if no ACK is received.

        Parameters
        ----------
        *fields : str
            Frame fields. Example: "Noffz", "generate", "A2B", "1000"

        Returns
        -------
        str
            The ACK string returned by LabVIEW.

        Raises
        ------
        RuntimeError
            If no ACK is received after all retries.
        """
        frame = self.build_frame(*fields)

        for attempt in range(1, self.max_retries + 1):
            logger.info(
                "Sending frame (attempt %d/%d): %s", attempt, self.max_retries, frame
            )
            self._send_raw(frame)

            try:
                response = self._recv_frame(timeout=self.ack_timeout)
                if response == "ACK":
                    logger.info("ACK received from LabVIEW.")
                    return response
                else:
                    logger.warning(
                        "Expected ACK but got '%s'. Retrying...", response
                    )
            except TimeoutError:
                logger.warning(
                    "ACK timeout on attempt %d. Retrying in %.1f s...",
                    attempt, self.retry_delay,
                )

            if attempt < self.max_retries:
                time.sleep(self.retry_delay)

        raise RuntimeError(
            f"No ACK received from LabVIEW after {self.max_retries} attempts."
        )

    def wait_for_result(self) -> dict:
        """
        Block until LabVIEW sends a result frame (PASS, FAIL, DONE, or <values>).
        Uses the long rx_timeout (default 30 min).

        Returns
        -------
        dict with keys:
            status  : "PASS" | "FAIL" | "DONE" | "DATA"
            fields  : list[str] – parsed fields if the response is a frame,
                      or [raw_string] for keyword responses
        """
        logger.info(
            "Waiting for result (timeout=%.0f s / %.1f min)...",
            self.rx_timeout, self.rx_timeout / 60,
        )
        raw = self._recv_frame(timeout=self.rx_timeout)


        if raw in ("PASS", "FAIL", "DONE"):
            logger.info("Result received: %s", raw)
            return {"status": raw, "fields": [raw]}

        # Try to parse as a structured frame
        try:
            fields = self.parse_frame(raw)
            logger.info("Data frame received: %s", fields)
            return {"status": "DATA", "fields": fields}
        except ValueError:
            logger.warning("Unrecognised response: %s", raw)
            return {"status": "UNKNOWN", "fields": [raw]}

    def run_test(self, *fields: str) -> dict:
        """
        Convenience method: send a command and then wait for the test result.

        Parameters
        ----------
        *fields : str
            Frame fields for the test command.

        Returns
        -------
        dict
            Result dict from wait_for_result().
        """
        self.send_command(*fields)
        return self.wait_for_result()


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    HOST = "localhost"
    PORT = 10000

    # Define the tests to run – each tuple becomes one frame
    test_commands = [
        ("Noffz", "generate", "A2B", "1000", "48000", "0.1", "audio"),
        ("Noffz", "measure", "B2A", "2000", "44100", "0.5", "audio"),
        ("Noffz", "analyze", "loopback", "48000", "thd"),
    ]

    with LabVIEWClient(host=HOST, port=PORT, rx_timeout=1800, max_retries=3) as client:
        for cmd in test_commands:
            logger.info("--- Starting test: %s ---", cmd)
            try:
                result = client.run_test(*cmd)
                logger.info(
                    "Test finished | status=%s | fields=%s",
                    result["status"], result["fields"]
                )
                if result["status"] == "FAIL":
                    logger.error("Test FAILED. Stopping sequence.")
                    break
                if result["status"] == "DONE":
                    logger.info("LabVIEW reported DONE. All tests complete.")
                    break
            except (TimeoutError, RuntimeError, ConnectionError) as exc:
                logger.error("Communication error: %s", exc)
                break