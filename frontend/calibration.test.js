const assert = require("node:assert/strict");
const test = require("node:test");

const {
  createPitchCalibrationController,
} = require("./calibration.js");

test("keeps a manually moved radar point when a new video point is matched", async () => {
  const manualPitchPoint = [43.25, 21.75];
  const state = {
    calibrating: true,
    clickedPoints: [[100, 100], [400, 100], [400, 300], [100, 300]],
    clickIds: ["manual-1", "auto-2", "auto-3", "auto-4"],
    selectedPitchPoints: [
      manualPitchPoint,
      [105, 0],
      [105, 68],
      [0, 68],
    ],
    selectedLandmarkIds: [null, "corner-L-0", "corner-L-W", "corner-0-W"],
    activeCalibrationPointIndex: 3,
    draggingCalibrationPointIndex: null,
    calibrationPointerId: null,
    calibrationDragStart: null,
    calibrationDragMoved: false,
    calibrationEstimate: {
      status: "predicted",
      confidence: 0,
      points: [
        { pitch_point: manualPitchPoint, landmark_id: null },
        { pitch_point: [105, 0], landmark_id: "corner-L-0" },
        { pitch_point: [105, 68], landmark_id: "corner-L-W" },
        { pitch_point: [0, 68], landmark_id: "corner-0-W" },
      ],
    },
    calibrationRequestSequence: 0,
    calibrationRequestInProgress: false,
    calibrationClientId: "test-client",
    calibrationAmbiguousSide: false,
    calibrationSideResolved: false,
    calibrationFlipHalf: false,
    previousCalibration: null,
    anchorTimeSec: 0,
    calibrationApplied: false,
  };
  const fetchCalls = [];
  const originalFetch = global.fetch;
  const applyButton = { textContent: "", disabled: false };
  global.fetch = async (url, options) => {
    fetchCalls.push(url);
    if (url.includes("/auto/")) {
      const request = JSON.parse(options.body);
      return {
        ok: true,
        json: async () => ({
          status: "predicted",
          message: "Suggestion needs review.",
          confidence: 0.6,
          request_seq: request.request_seq,
          click_ids: request.click_ids,
          points: [
            { click_id: "manual-1", pitch_point: [0, 0], landmark_id: "corner-0-0", status: "predicted" },
            { click_id: "auto-2", pitch_point: [105, 0], landmark_id: "corner-L-0", status: "predicted" },
            { click_id: "auto-3", pitch_point: [105, 68], landmark_id: "corner-L-W", status: "predicted" },
            { click_id: "auto-4", pitch_point: [0, 68], landmark_id: "corner-0-W", status: "predicted" },
            { click_id: request.click_ids[4], pitch_point: [52.5, 34], landmark_id: "center", status: "predicted" },
          ],
        }),
      };
    }
    const request = JSON.parse(options.body);
    return {
      ok: true,
      json: async () => ({
        status: "confirmed",
        message: "5/5 pairs are RANSAC inliers.",
        pair_count: 5,
        inlier_count: 5,
        confidence: 1,
        inliers: [true, true, true, true, true],
        click_ids: request.click_ids,
        request_seq: request.request_seq,
        homography: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
      }),
    };
  };

  const controller = createPitchCalibrationController({
    state,
    elements: {
      calibProgress: { textContent: "", style: {} },
      calibUndoBtn: { disabled: false },
      calibApplyBtn: applyButton,
      calibBannerText: { textContent: "" },
    },
    callbacks: {
      getCurrentJob: () => ({ job_id: "1234abcd" }),
      getPitchDimensions: () => ({ pitchLength: 105, pitchWidth: 68 }),
      getPitchGeometry: () => ({
        worldWidth: 113,
        pitchWidth: 105,
        pitchHeight: 68,
        margin: 4,
      }),
      drawPitchFrame: () => {},
      setStatus: () => {},
      saveSessionJob: () => {},
    },
  });

  try {
    await controller.addVideoPoint([250, 320]);
  } finally {
    global.fetch = originalFetch;
  }

  assert.equal(state.clickedPoints.length, 5);
  assert.deepEqual(state.selectedPitchPoints[0], manualPitchPoint);
  assert.equal(state.selectedLandmarkIds[0], null);
  assert.deepEqual(state.calibrationEstimate.points[0].pitch_point, manualPitchPoint);
  assert.equal(state.calibrationEstimate.points[0].status, "confirmed");
  assert.equal(state.calibrationEstimate.status, "confirmed");
  assert.equal(applyButton.disabled, false);
  assert.equal(fetchCalls.length, 2);
});

test("ignores an older auto-match response after a newer click request", async () => {
  const state = {
    calibrating: true,
    clickedPoints: [],
    clickIds: [],
    selectedPitchPoints: [],
    selectedLandmarkIds: [],
    calibrationRequestSequence: 0,
    calibrationRequestInProgress: false,
    calibrationClientId: "race-client",
    calibrationAmbiguousSide: false,
    calibrationSideResolved: false,
    calibrationFlipHalf: false,
    anchorTimeSec: 0,
  };
  const pending = [];
  const originalFetch = global.fetch;
  const controller = createPitchCalibrationController({
    state,
    elements: {
      calibProgress: { textContent: "", style: {} },
      calibUndoBtn: { disabled: false },
      calibApplyBtn: { disabled: false },
      calibBannerText: { textContent: "" },
    },
    callbacks: {
      getCurrentJob: () => ({ job_id: "1234abcd" }),
      getPitchDimensions: () => ({ pitchLength: 105, pitchWidth: 68 }),
      drawPitchFrame: () => {},
      setStatus: () => {},
      saveSessionJob: () => {},
    },
  });
  global.fetch = (url, options) => new Promise((resolve) => {
    pending.push({ resolve, body: JSON.parse(options.body), signal: options.signal });
  });
  try {
    let firstRequest;
    for (let index = 0; index < 5; index++) {
      firstRequest = controller.addVideoPoint([100 + index * 30, 120 + index * 20]);
    }
    const oldRequest = pending[0];
    const newestRequestPromise = controller.addVideoPoint([280, 260]);
    const newestRequest = pending[1];
    const makeResponse = (request, message) => ({
      ok: true,
      json: async () => ({
        status: "collecting",
        message,
        request_seq: request.body.request_seq,
        points: request.body.click_ids.map((click_id) => ({
          click_id,
          pitch_point: null,
          landmark_id: null,
          status: "predicted",
          confidence: 0,
        })),
      }),
    });
    oldRequest.resolve(makeResponse(oldRequest, "stale"));
    await firstRequest;
    newestRequest.resolve(makeResponse(newestRequest, "latest"));
    await newestRequestPromise;
    assert.equal(oldRequest.signal.aborted, true);
    assert.equal(state.clickedPoints.length, 6);
    assert.equal(state.calibrationEstimate.message, "latest");
    assert.equal(state.calibrationEstimate.points.length, 6);
  } finally {
    global.fetch = originalFetch;
  }
});
