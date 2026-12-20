// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import {
  cleanup,
  render,
  screen,
  fireEvent,
  waitFor,
} from "@testing-library/react";
import { App } from "./main";

const file = new File(["test"], "tray.jpg", { type: "image/jpeg" });
const basic = {
  screening_category: "unable_to_assess",
  classification_confidence: null,
  warnings: ["Small crop"],
  quality_status: "small",
};
const result = {
  width: 100,
  height: 200,
  total_prawns: 1,
  prawns: [
    {
      ...basic,
      id: 1,
      bounding_box: [10, 20, 80, 120],
      detection_confidence: 0.9,
    },
  ],
  summary: { unable_to_assess: 1 },
  warnings: [],
  screening_performed: true,
};
const answer = (value: unknown) => ({ ok: true, json: async () => value });
beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (path) =>
      answer(
        path === "/api/model-info"
          ? {
              detection: { available: true },
              classification: { available: true },
            }
          : path === "/api/samples"
            ? []
            : path === "/api/health-screen"
              ? basic
              : result,
      ),
    ),
  );
  URL.createObjectURL = vi.fn(() => "blob:image");
  URL.revokeObjectURL = vi.fn();
  HTMLImageElement.prototype.decode = vi.fn(async () => {});
  window.scrollTo = vi.fn();
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});
it("offers rear-camera capture and an independent file picker after cancellation", async () => {
  render(<App />);
  await screen.findByText("Models ready");
  const input = screen.getByLabelText("Camera input");
  expect(input.getAttribute("capture")).toBe("environment");
  const click = vi.spyOn(input, "click");
  fireEvent.click(screen.getByText("Capture photo"));
  expect(click).toHaveBeenCalled();
  fireEvent.change(input, { target: { files: [] } });
  expect(screen.getByText("Upload image")).toBeTruthy();
});
it("shows invalid file error", async () => {
  render(<App />);
  fireEvent.change(screen.getByLabelText("Upload image file"), {
    target: { files: [new File(["x"], "x.txt")] },
  });
  expect((await screen.findByRole("alert")).textContent).toContain("JPEG");
});
it("validates, previews, counts, aligns, zooms, toggles, inspects, exports and resets", async () => {
  render(<App />);
  fireEvent.change(screen.getByLabelText("Upload image file"), {
    target: { files: [file] },
  });
  await screen.findByAltText("Photo preview");
  await screen.findByText("Models ready");
  fireEvent.click(screen.getByText("Analyze check tray"));
  const box = await screen.findByLabelText("Inspect prawn 1");
  expect(box.style.left).toBe("10%");
  expect(box.style.height).toBe("50%");
  fireEvent.click(box);
  expect(screen.getByText("Small crop")).toBeTruthy();
  fireEvent.click(screen.getByLabelText("Zoom in"));
  expect(box.parentElement?.style.width).toBe("150%");
  fireEvent.click(screen.getByText("Original"));
  expect(screen.queryByLabelText("Inspect prawn 1")).toBeNull();
  const save = vi
    .spyOn(HTMLAnchorElement.prototype, "click")
    .mockImplementation(() => {});
  fireEvent.click(screen.getByText("Download report"));
  expect(save).toHaveBeenCalled();
  fireEvent.change(screen.getByLabelText("Individual close-up file"), {
    target: { files: [file] },
  });
  await screen.findByText("Reassessed from close-up");
  fireEvent.click(screen.getByText("Analyze another photo"));
  await waitFor(() => expect(screen.getByText("Capture photo")).toBeTruthy());
});
