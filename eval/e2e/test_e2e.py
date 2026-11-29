"""Playwright E2E test suite for Drum Score Maker.

Tests the full user flow:
1. Open frontend (E2E_FRONTEND_URL, default http://localhost:3000)
2. Upload a synthetic WAV from eval/data/
3. Submit job and wait for `done` status
4. Verify PDF preview container & download links (PDF, MIDI, MusicXML)
5. Trigger rerender with updated BPM/quantize settings and verify completion

Set `E2E_FRONTEND_URL` and `E2E_API_URL` to target running servers.
If the frontend server is not reachable, the live-server test is skipped cleanly
with an explicit message so `make test` / `pytest eval/e2e` does not hang.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

import pytest

FRONTEND_URL = os.environ.get("E2E_FRONTEND_URL", "http://localhost:3000")
API_URL = os.environ.get("E2E_API_URL", "http://localhost:8000")
SAMPLE_WAV = Path(__file__).resolve().parent.parent / "data" / "track_01_8beat_70bpm_drums.wav"


def _is_url_reachable(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 500
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def test_sample_wav_exists_for_e2e() -> None:
    """Verify the synthetic WAV fixture used by E2E tests exists."""
    assert SAMPLE_WAV.exists(), f"Missing sample WAV for E2E: {SAMPLE_WAV}"


@pytest.mark.skipif(
    not _is_url_reachable(FRONTEND_URL),
    reason=f"Frontend server not reachable at {FRONTEND_URL}. Start frontend + API to run live E2E.",
)
def test_full_upload_transcribe_preview_and_rerender() -> None:
    """End-to-end browser test against running frontend and backend."""
    from playwright.sync_api import expect, sync_playwright

    assert SAMPLE_WAV.exists(), f"Missing sample WAV: {SAMPLE_WAV}"

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context()
        page = context.new_page()

        try:
            page.goto(FRONTEND_URL, wait_until="networkidle")

            # 1. Upload WAV file
            file_input = page.get_by_test_id("file-input")
            file_input.set_input_files(str(SAMPLE_WAV))
            expect(page.get_by_test_id("selected-filename")).to_contain_text(SAMPLE_WAV.name)

            # 2. Submit job
            submit_btn = page.get_by_test_id("submit-button")
            expect(submit_btn).to_be_enabled()
            submit_btn.click()

            # 3. Wait for job completion (PDF preview appears when status == done)
            pdf_preview = page.get_by_test_id("pdf-preview-container")
            expect(pdf_preview).to_be_visible(timeout=180_000)

            # 4. Verify download links for PDF, MIDI, and MusicXML
            for testid, expected_suffix in (
                ("download-pdf", "/score.pdf"),
                ("download-midi", "/score.mid"),
                ("download-musicxml", "/score.musicxml"),
            ):
                link = page.get_by_test_id(testid)
                expect(link).to_be_visible()
                href = link.get_attribute("href")
                assert href is not None and expected_suffix in href

                # Verify downloadable resource responds HTTP 200
                resp = page.request.get(href)
                assert resp.status == 200, f"Expected 200 for {href}, got {resp.status}"
                assert len(resp.body()) > 0

            # 5. Test rerender with modified BPM and quantization
            bpm_input = page.get_by_test_id("rerender-bpm-input")
            bpm_input.fill("140")
            quantize_select = page.get_by_test_id("rerender-quantize-select")
            quantize_select.select_option("16th")

            rerender_btn = page.get_by_test_id("rerender-button")
            expect(rerender_btn).to_be_enabled()
            rerender_btn.click()

            # Wait for rerender to finish and PDF preview to be visible again
            expect(pdf_preview).to_be_visible(timeout=60_000)
        finally:
            context.close()
            browser.close()
