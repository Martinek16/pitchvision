(function (root, factory) {
  const calibration = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = calibration;
  } else {
    root.PitchVisionCalibration = calibration;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  function buildCalibrationLandmarks(lengthM, widthM) {
    const length = Number(lengthM);
    const width = Number(widthM);
    const centerX = length / 2;
    const centerY = width / 2;
    const points = [
      { id: "corner-0-0", label: "Pitch corner · x=0, y=0", point: [0, 0] },
      { id: "corner-L-0", label: "Pitch corner · x=L, y=0", point: [length, 0] },
      { id: "corner-L-W", label: "Pitch corner · x=L, y=W", point: [length, width] },
      { id: "corner-0-W", label: "Pitch corner · x=0, y=W", point: [0, width] },
      { id: "halfway-0", label: "Halfway line · y=0", point: [centerX, 0] },
      { id: "halfway-W", label: "Halfway line · y=W", point: [centerX, width] },
      { id: "center", label: "Center spot", point: [centerX, centerY] },
      { id: "penalty-0", label: "Penalty spot · x=11", point: [11, centerY] },
      { id: "penalty-L", label: "Penalty spot · x=L−11", point: [length - 11, centerY] },
    ];

    const addBoxCorners = (prefix, x1, x2, halfWidth, label) => {
      points.push(
        { id: `${prefix}-near-top`, label: `${label} corner · x=${x1.toFixed(1)}, y=${(centerY - halfWidth).toFixed(1)}`, point: [x1, centerY - halfWidth] },
        { id: `${prefix}-far-top`, label: `${label} corner · x=${x2.toFixed(1)}, y=${(centerY - halfWidth).toFixed(1)}`, point: [x2, centerY - halfWidth] },
        { id: `${prefix}-far-bottom`, label: `${label} corner · x=${x2.toFixed(1)}, y=${(centerY + halfWidth).toFixed(1)}`, point: [x2, centerY + halfWidth] },
        { id: `${prefix}-near-bottom`, label: `${label} corner · x=${x1.toFixed(1)}, y=${(centerY + halfWidth).toFixed(1)}`, point: [x1, centerY + halfWidth] },
      );
    };
    addBoxCorners("left-penalty", 0, 16.5, 20.16, "Left penalty-area");
    addBoxCorners("right-penalty", length - 16.5, length, 20.16, "Right penalty-area");
    addBoxCorners("left-goal", 0, 5.5, 9.16, "Left goal-area");
    addBoxCorners("right-goal", length - 5.5, length, 9.16, "Right goal-area");

    for (const [id, label, angle] of [
      ["right", "Center-circle right", 0],
      ["bottom-right", "Center-circle bottom-right", 45],
      ["bottom", "Center-circle bottom", 90],
      ["bottom-left", "Center-circle bottom-left", 135],
      ["left", "Center-circle left", 180],
      ["top-left", "Center-circle top-left", 225],
      ["top", "Center-circle top", 270],
      ["top-right", "Center-circle top-right", 315],
    ]) {
      const angleRadians = (angle / 180) * Math.PI;
      points.push({
        id: `center-circle-${id}`,
        label,
        point: [
          centerX + 9.15 * Math.cos(angleRadians),
          centerY + 9.15 * Math.sin(angleRadians),
        ],
      });
    }
    points.push(
      { id: "left-penalty-arc-apex", label: "Left penalty-arc apex", point: [20.15, centerY] },
      { id: "right-penalty-arc-apex", label: "Right penalty-arc apex", point: [length - 20.15, centerY] },
    );

    return points.filter(
      ({ point }) => point[0] >= 0 && point[0] <= length && point[1] >= 0 && point[1] <= width
    );
  }

  function mergeAutoEstimatesWithManualOverrides(
    autoPoints,
    records,
  ) {
    const estimatesByClickId = new Map(
      autoPoints.filter((point) => point?.click_id != null)
        .map((point) => [String(point.click_id), point])
    );
    return records.map((record) => {
      const estimate = estimatesByClickId.get(record.clickId) || {};
      if (record.isManualLocked && Array.isArray(record.pitchXY)) {
        const confirmed = estimate.status === "confirmed";
        return {
          ...estimate,
          click_id: record.clickId,
          image_point: record.imageXY.slice(),
          pitch_point: record.pitchXY.slice(),
          landmark_id: null,
          source: "manual",
          status: confirmed ? "confirmed" : "predicted",
          confidence: confirmed ? estimate.confidence : 0,
        };
      }
      return {
        ...estimate,
        click_id: record.clickId,
        image_point: record.imageXY.slice(),
      };
    });
  }

  function createPitchCalibrationController({ state, elements, callbacks }) {
    let generatedClickId = 0;
    function newClickId() {
      if (typeof crypto !== "undefined" && crypto.randomUUID) return crypto.randomUUID();
      generatedClickId += 1;
      return `click-${Date.now()}-${generatedClickId}`;
    }

    function ensureClickIds() {
      if (!Array.isArray(state.clickIds)) state.clickIds = [];
      while (state.clickIds.length < state.clickedPoints.length) {
        state.clickIds.push(newClickId());
      }
      state.clickIds.length = state.clickedPoints.length;
    }

    function clickRecords() {
      ensureClickIds();
      return state.clickedPoints.map((imageXY, index) => ({
        clickId: state.clickIds[index],
        imageXY: imageXY.slice(),
        pitchXY: Array.isArray(state.selectedPitchPoints[index])
          ? state.selectedPitchPoints[index].slice()
          : null,
        isManualLocked: state.selectedLandmarkIds[index] == null
          && Array.isArray(state.selectedPitchPoints[index]),
        source: state.selectedLandmarkIds[index] == null
          && Array.isArray(state.selectedPitchPoints[index])
          ? "manual"
          : "auto",
      }));
    }

    function beginRequest() {
      state.activeCalibrationAbortController?.abort();
      const controller = new AbortController();
      state.activeCalibrationAbortController = controller;
      return {
        requestId: ++state.calibrationRequestSequence,
        controller,
      };
    }

    function cancelActiveRequest() {
      state.activeCalibrationAbortController?.abort();
      state.activeCalibrationAbortController = null;
      state.calibrationRequestSequence++;
      state.calibrationRequestInProgress = false;
    }

    function hasCompletePairs() {
      return state.clickedPoints.length >= 4
        && state.clickedPoints.length === state.selectedPitchPoints.length
        && state.selectedPitchPoints.every(Array.isArray);
    }

    function syncPitchPoints() {
      ensureClickIds();
      const { pitchLength, pitchWidth } = callbacks.getPitchDimensions();
      const landmarks = new Map(
        buildCalibrationLandmarks(pitchLength, pitchWidth)
          .map(({ id, point }) => [id, point])
      );
      const estimatePoints = Array.isArray(state.calibrationEstimate?.points)
        ? mergeAutoEstimatesWithManualOverrides(
          state.calibrationEstimate.points,
          clickRecords(),
        )
        : [];
      const estimatesByClickId = new Map(
        estimatePoints.map((point) => [String(point.click_id), point])
      );
      const nextPitchPoints = [];
      const nextLandmarkIds = [];
      let missingLandmark = false;

      for (let index = 0; index < state.clickedPoints.length; index++) {
        const currentPoint = state.selectedPitchPoints[index];
        const currentId = state.selectedLandmarkIds[index];
        const estimate = estimatesByClickId.get(String(state.clickIds[index])) || {};
        const manualPoint = currentId == null && Array.isArray(currentPoint)
          ? currentPoint
          : estimate.landmark_id == null && Array.isArray(estimate.pitch_point)
            ? estimate.pitch_point
            : null;
        if (manualPoint) {
          nextPitchPoints.push(manualPoint.slice());
          nextLandmarkIds.push(null);
          continue;
        }

        const landmarkId = estimate.landmark_id ?? currentId ?? null;
        const landmarkPoint = landmarks.get(landmarkId);
        if (landmarkPoint) {
          nextPitchPoints.push(landmarkPoint);
          nextLandmarkIds.push(landmarkId);
          continue;
        }

        if (landmarkId !== null) missingLandmark = true;
        nextPitchPoints.push(null);
        nextLandmarkIds.push(null);
      }

      if (state.calibrationEstimate && Array.isArray(state.calibrationEstimate.points)) {
        state.calibrationEstimate = {
          ...state.calibrationEstimate,
          points: state.clickedPoints.map((imagePoint, index) => ({
            ...(estimatesByClickId.get(String(state.clickIds[index])) || {}),
            click_id: state.clickIds[index],
            image_point: imagePoint.slice(),
            pitch_point: nextPitchPoints[index],
            landmark_id: nextLandmarkIds[index],
          })),
        };
      }
      state.selectedPitchPoints = nextPitchPoints;
      state.selectedLandmarkIds = nextLandmarkIds;
      if (missingLandmark && state.calibrating) {
        callbacks.setStatus(
          "Some automatic landmarks no longer fit the pitch dimensions; match or place them again.",
          "working",
        );
      }
    }

    function drawPitchOverlay(ctx, toX, toY) {
      ensureClickIds();
      const outline = state.calibrationEstimate?.visible_pitch_outline;
      if (Array.isArray(outline) && outline.length >= 3) {
        ctx.save();
        ctx.beginPath();
        outline.forEach((point, index) => {
          const x = toX(point[0]);
          const y = toY(point[1]);
          if (index === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.closePath();
        ctx.strokeStyle = "rgba(245, 184, 75, 0.9)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.stroke();
        ctx.restore();
      }
      const points = Array.isArray(state.calibrationEstimate?.points)
        ? state.calibrationEstimate.points
        : [];
      const pointsByClickId = new Map(
        points.filter((point) => point?.click_id != null)
          .map((point) => [String(point.click_id), point])
      );
      clickRecords().forEach((record, index) => {
        const point = pointsByClickId.get(record.clickId);
        if (!point) return;
        if (!Array.isArray(point.pitch_point)) return;
        const x = toX(point.pitch_point[0]);
        const y = toY(point.pitch_point[1]);
        const confirmed = point.status === "confirmed";
        const selected = record.clickId === state.clickIds[state.activeCalibrationPointIndex];
        ctx.save();
        ctx.beginPath();
        ctx.arc(x, y, selected ? 7 : 6, 0, Math.PI * 2);
        ctx.fillStyle = confirmed ? "#a3d977" : "rgba(245, 184, 75, 0.18)";
        ctx.strokeStyle = selected ? "#ffffff" : confirmed ? "#a3d977" : "#f5b84b";
        ctx.lineWidth = selected ? 2.5 : confirmed ? 2 : 1.5;
        if (!confirmed) ctx.setLineDash([3, 2]);
        ctx.fill();
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = confirmed ? "#101713" : "#f5b84b";
        ctx.font = '500 9px "JetBrains Mono", monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(index + 1), x, y);
        ctx.restore();
      });
    }

    function drawVideoOverlay(ctx, scaleX, scaleY) {
      state.clickedPoints.forEach((point, index) => {
        const x = point[0] * scaleX;
        const y = point[1] * scaleY;
        const color = "#a3d977";
        const label = String(index + 1);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x - 7, y);
        ctx.lineTo(x + 7, y);
        ctx.moveTo(x, y - 7);
        ctx.lineTo(x, y + 7);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(x, y, 2.5, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
        ctx.font = '500 11px "JetBrains Mono", monospace';
        const pillWidth = ctx.measureText(label).width + 10;
        ctx.beginPath();
        ctx.roundRect(x + 8, y - 22, pillWidth, 18, 4);
        ctx.fillStyle = "rgba(12, 13, 15, 0.84)";
        ctx.fill();
        ctx.fillStyle = color;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(label, x + 13, y - 13);
        ctx.restore();
      });
    }

    function updateUI() {
      const count = state.clickedPoints.length;
      const estimates = Array.isArray(state.calibrationEstimate?.points)
        ? state.calibrationEstimate.points
        : [];
      const confirmed = state.calibrationEstimate?.status === "confirmed"
        && (!state.calibrationAmbiguousSide || state.calibrationSideResolved)
        && count >= 5
        && estimates.length === count
        && estimates.every((point) =>
          point.status === "confirmed" && Array.isArray(point.pitch_point)
        )
        && hasCompletePairs();
      elements.calibProgress.textContent = `${count} points`;
      elements.calibProgress.style.display = state.calibrating || count > 0 ? "inline" : "none";
      elements.calibUndoBtn.disabled = count === 0;
      elements.calibApplyBtn.textContent = "Apply";
      elements.calibApplyBtn.disabled = !confirmed || state.calibrationRequestInProgress;
      if (elements.calibFlipHalfBtn) {
        elements.calibFlipHalfBtn.hidden = !state.calibrationAmbiguousSide
          && !state.calibrationFlipHalf;
        elements.calibFlipHalfBtn.textContent = state.calibrationSideResolved
          ? "Flip Half"
          : "Choose This Half";
      }

      if (!state.calibrating) return;
      elements.calibBannerText.textContent = state.calibrationAmbiguousSide && !state.calibrationSideResolved
        ? "Pitch side is ambiguous. Choose this half or move a point to its correct radar position."
        : state.calibrationRequestInProgress
        ? `Checking ${count} point pair(s)…`
        : count === 4 && state.calibrationEstimate?.status === "confirmed"
          ? "Four pairs fit exactly; add a fifth point to confirm RANSAC reliability."
          : state.calibrationEstimate?.message
            || `${count} video point(s) collected. The radar will suggest numbered pairs automatically.`;
    }

    function exit(completed) {
      state.calibrating = false;
      cancelActiveRequest();
      elements.calibBanner.classList.remove("visible");
      elements.arCanvas.classList.remove("calibrating");
      elements.radarCanvas.classList.remove("calibrating");
      elements.radarCanvas.style.cursor = "";
      elements.radarCanvas.style.touchAction = "";
      elements.radarCanvas.setAttribute("aria-label", "Interactive 2D pitch radar");
      elements.calibBtn.classList.remove("active");
      state.draggingCalibrationPointIndex = null;
      state.calibrationDragStart = null;

      if (completed) {
        state.previousCalibration = null;
        state.activeCalibrationPointIndex = null;
        elements.calibBtn.classList.add("done");
      } else {
        state.clickedPoints = state.previousCalibration ? state.previousCalibration.imagePoints : [];
        state.clickIds = state.previousCalibration ? state.previousCalibration.clickIds : [];
        state.selectedPitchPoints = state.previousCalibration ? state.previousCalibration.pitchPoints : [];
        state.selectedLandmarkIds = state.previousCalibration ? state.previousCalibration.landmarkIds : [];
        state.calibrationEstimate = state.previousCalibration ? state.previousCalibration.estimate : null;
        state.calibrationAmbiguousSide = state.previousCalibration
          ? state.previousCalibration.ambiguousSide
          : false;
        state.calibrationSideResolved = state.previousCalibration
          ? state.previousCalibration.sideResolved
          : false;
        state.calibrationFlipHalf = state.previousCalibration
          ? state.previousCalibration.flipHalf
          : false;
        state.previousCalibration = null;
        state.activeCalibrationPointIndex = state.clickedPoints.length ? state.clickedPoints.length - 1 : null;
        elements.calibBtn.classList.toggle("done", state.clickedPoints.length >= 4);
      }

      syncPitchPoints();
      updateUI();
      callbacks.drawPitchFrame(callbacks.getCurrentFrame());
      callbacks.saveSessionJob();
      callbacks.updateWorkflowUI();
    }

    function finishCalibration() {
      if (
        !state.calibrating
        || state.clickedPoints.length < 5
        || state.calibrationEstimate?.status !== "confirmed"
        || state.calibrationEstimate.points.length !== state.clickedPoints.length
        || state.calibrationEstimate.points.some((point) =>
          point.status !== "confirmed" || !Array.isArray(point.pitch_point)
        )
        || !hasCompletePairs()
        || (state.calibrationAmbiguousSide && !state.calibrationSideResolved)
      ) {
        callbacks.setStatus(
          state.calibrationAmbiguousSide && !state.calibrationSideResolved
            ? "Choose the visible half or manually place a point before applying calibration."
            : state.calibrationEstimate?.message
            || "Add a fifth matching point to confirm the calibration with RANSAC.",
          "working",
        );
        return;
      }
      state.calibrationApplied = true;
      exit(true);
      if (callbacks.getTrackingData()) {
        callbacks.setAnalysisInProgress(true);
        callbacks.updateWorkflowUI();
        callbacks.applyReanchorNow();
      } else {
        callbacks.setStatus(`${state.clickedPoints.length} calibration pairs ready · run analysis`, "done");
        callbacks.updateWorkflowUI();
      }
    }

    function startCalibration() {
      if (!callbacks.getCurrentJob()) return;
      if (state.calibrating) {
        exit(false);
        callbacks.setStatus("Calibration cancelled", "idle");
        return;
      }
      elements.video.pause();
      state.previousCalibration = {
        imagePoints: state.clickedPoints.slice(),
        clickIds: (state.clickIds || []).slice(),
        pitchPoints: state.selectedPitchPoints.slice(),
        landmarkIds: state.selectedLandmarkIds.slice(),
        estimate: state.calibrationEstimate
          ? JSON.parse(JSON.stringify(state.calibrationEstimate))
          : null,
        ambiguousSide: state.calibrationAmbiguousSide,
        sideResolved: state.calibrationSideResolved,
        flipHalf: state.calibrationFlipHalf,
      };
      state.clickedPoints = state.previousCalibration.imagePoints.slice();
      state.clickIds = state.previousCalibration.clickIds.slice();
      state.selectedPitchPoints = state.previousCalibration.pitchPoints.slice();
      state.selectedLandmarkIds = state.previousCalibration.landmarkIds.slice();
      state.activeCalibrationPointIndex = state.clickedPoints.length
        ? state.clickedPoints.length - 1
        : null;
      state.calibrationEstimate = state.previousCalibration.estimate;
      state.calibrationAmbiguousSide = state.previousCalibration.ambiguousSide;
      state.calibrationSideResolved = state.previousCalibration.sideResolved;
      state.calibrationFlipHalf = state.previousCalibration.flipHalf;
      state.calibrationRequestSequence++;
      state.calibrationRequestInProgress = false;
      state.calibrating = true;
      state.anchorTimeSec = Number.isFinite(elements.video.currentTime)
        ? elements.video.currentTime
        : 0;
      callbacks.saveSessionJob();
      elements.calibBtn.classList.remove("done");
      elements.calibBtn.classList.add("active");
      elements.calibBanner.classList.add("visible");
      elements.arCanvas.classList.add("calibrating");
      elements.radarCanvas.classList.remove("calibrating");
      elements.radarCanvas.style.cursor = "crosshair";
      elements.radarCanvas.style.touchAction = "none";
      elements.radarCanvas.setAttribute(
        "aria-label",
        "2D pitch radar preview. Click or drag numbered calibration points to adjust them.",
      );
      updateUI();
      callbacks.updateWorkflowUI();
      callbacks.drawPitchFrame(null);
      callbacks.setStatus("Click video points first; adjust their numbered radar points if needed.", "working");
      callbacks.ensureRenderLoop();
    }

    function undo() {
      cancelActiveRequest();
      ensureClickIds();
      state.clickedPoints.pop();
      state.clickIds?.pop();
      state.selectedPitchPoints.pop();
      state.selectedLandmarkIds.pop();
      state.activeCalibrationPointIndex = state.clickedPoints.length
        ? state.clickedPoints.length - 1
        : null;
      if (Array.isArray(state.calibrationEstimate?.points)) {
        const remainingClickIds = new Set(state.clickIds.map(String));
        state.calibrationEstimate = {
          ...state.calibrationEstimate,
          points: state.calibrationEstimate.points.filter((point) =>
            remainingClickIds.has(String(point.click_id))
          ),
        };
      }
      updateUI();
      callbacks.drawPitchFrame(null);
      void requestAutoCalibrationMatch();
    }

    function pitchPointFromRadarEvent(event) {
      const rect = elements.radarCanvas.getBoundingClientRect();
      const { worldWidth, pitchWidth, pitchHeight, margin } = callbacks.getPitchGeometry();
      const scale = rect.width / worldWidth;
      if (!rect.width || !scale) return null;
      return [
        callbacks.clamp((event.clientX - rect.left) / scale - margin, 0, pitchWidth),
        callbacks.clamp((event.clientY - rect.top) / scale - margin, 0, pitchHeight),
      ];
    }

    function findCalibrationPointAt(event) {
      const rect = elements.radarCanvas.getBoundingClientRect();
      const { worldWidth, margin } = callbacks.getPitchGeometry();
      const scale = rect.width / worldWidth;
      let nearestIndex = null;
      let nearestDistance = 15 * 15;
      state.selectedPitchPoints.forEach((point, index) => {
        if (!Array.isArray(point)) return;
        const x = rect.left + (margin + point[0]) * scale;
        const y = rect.top + (margin + point[1]) * scale;
        const dx = event.clientX - x;
        const dy = event.clientY - y;
        const distance = dx * dx + dy * dy;
        if (distance <= nearestDistance) {
          nearestIndex = index;
          nearestDistance = distance;
        }
      });
      return nearestIndex;
    }

    function moveCalibrationPitchPoint(index, point) {
      if (index < 0 || index >= state.clickedPoints.length) return;
      cancelActiveRequest();
      const pitchPoint = [Number(point[0].toFixed(2)), Number(point[1].toFixed(2))];
      state.selectedPitchPoints[index] = pitchPoint;
      state.selectedLandmarkIds[index] = null;
      if (Math.abs(pitchPoint[0] - callbacks.getPitchDimensions().pitchLength / 2) > 1) {
        state.calibrationSideResolved = true;
      }
      ensureClickIds();
      const points = Array.from({ length: state.clickedPoints.length }, (_, pointIndex) =>
        state.calibrationEstimate?.points?.find(
          (item) => String(item.click_id) === String(state.clickIds[pointIndex])
        ) || {
          click_id: state.clickIds[pointIndex],
          image_point: state.clickedPoints[pointIndex].slice(),
          pitch_point: null,
          landmark_id: null,
          status: "predicted",
          confidence: 0,
        }
      );
      points[index] = {
        ...points[index],
        click_id: state.clickIds[index],
        image_point: state.clickedPoints[index].slice(),
        pitch_point: pitchPoint,
        landmark_id: null,
        status: "predicted",
        confidence: 0,
      };
      state.calibrationEstimate = {
        ...(state.calibrationEstimate || {}),
        status: "predicted",
        message: `Point ${index + 1} moved; checking the point pairs with RANSAC…`,
        collected_points: state.clickedPoints.length,
        required_points: 4,
        confidence: 0,
        homography: null,
        points,
      };
      state.activeCalibrationPointIndex = index;
      updateUI();
      callbacks.drawPitchFrame(null);
    }

    async function validateCalibrationPairs(allowConfirm = true) {
      const pairCount = state.selectedPitchPoints.filter(Array.isArray).length;
      if (pairCount < 4) {
        const remaining = 4 - pairCount;
        state.calibrationEstimate = {
          ...(state.calibrationEstimate || {}),
          status: "collecting",
          message: `${pairCount} pairs · ${remaining} more needed`,
          collected_points: pairCount,
          required_points: 4,
        };
        updateUI();
        callbacks.drawPitchFrame(null);
        callbacks.saveSessionJob();
        callbacks.setStatus(state.calibrationEstimate.message, "working");
        return;
      }
      if (!hasCompletePairs()) {
        const missing = state.selectedPitchPoints.filter((point) => !Array.isArray(point)).length;
        state.calibrationEstimate = {
          ...(state.calibrationEstimate || {}),
          status: "predicted",
          message: `${missing} radar point(s) still need a position.`,
          collected_points: state.clickedPoints.length,
          required_points: 4,
        };
        updateUI();
        callbacks.setStatus(state.calibrationEstimate.message, "working");
        return;
      }

      const dimensions = callbacks.getPitchDimensions();
      const job = callbacks.getCurrentJob();
      if (!dimensions || !job) return;
      const { requestId, controller: requestController } = beginRequest();
      const records = clickRecords();
      state.calibrationRequestInProgress = true;
      if (state.calibrationEstimate) {
        state.calibrationEstimate = {
          ...state.calibrationEstimate,
          status: "predicted",
          message: `Checking ${state.clickedPoints.length} pairs with RANSAC…`,
          points: state.calibrationEstimate.points.map((point) => ({
            ...point,
            status: "predicted",
            confidence: 0,
          })),
        };
      }
      updateUI();
      try {
        const response = await fetch(`/api/calibration/validate/${job.job_id}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image_points: records.map((record) => record.imageXY),
            pitch_points: records.map((record) => record.pitchXY),
            click_ids: records.map((record) => record.clickId),
            client_id: state.calibrationClientId || "calibration-ui",
            request_seq: requestId,
            anchor_time_sec: state.anchorTimeSec,
            pitch_length_m: dimensions.pitchLength,
            pitch_width_m: dimensions.pitchWidth,
          }),
          signal: requestController.signal,
        });
        if (!response.ok) throw new Error(await readErrorDetail(response));
        const result = await response.json();
        if (requestId !== state.calibrationRequestSequence) return;
        applyCalibrationValidation(result, allowConfirm);
        syncPitchPoints();
        callbacks.setStatus(
          state.calibrationEstimate.message,
          state.calibrationEstimate.status === "confirmed" ? "done" : "working",
        );
      } catch (error) {
        if (error.name === "AbortError") return;
        if (requestId !== state.calibrationRequestSequence) return;
        state.calibrationEstimate = {
          ...(state.calibrationEstimate || {}),
          status: "predicted",
          message: `Could not validate pairs: ${error.message}`,
          collected_points: state.clickedPoints.length,
          required_points: 4,
          confidence: 0,
          homography: null,
          points: records.map((record, index) => ({
            click_id: record.clickId,
            image_point: record.imageXY,
            pitch_point: record.pitchXY,
            landmark_id: state.selectedLandmarkIds[index] ?? null,
            status: "predicted",
            confidence: 0,
          })),
        };
        callbacks.setStatus(state.calibrationEstimate.message, "working");
      } finally {
        if (requestId === state.calibrationRequestSequence) {
          state.activeCalibrationAbortController = null;
          state.calibrationRequestInProgress = false;
          updateUI();
          callbacks.drawPitchFrame(null);
          callbacks.saveSessionJob();
        }
      }
    }

    function applyCalibrationValidation(result, allowConfirm) {
      const previousEstimate = state.calibrationEstimate || {};
      const previousPoints = new Map(
        (previousEstimate.points || [])
          .filter((point) => point?.click_id != null)
          .map((point) => [String(point.click_id), point])
      );
      const resultInliers = new Map(
        (Array.isArray(result.click_ids) ? result.click_ids : []).map((clickId, index) => [
          String(clickId),
          Boolean(result.inliers[index]),
        ])
      );
      const confirmed = allowConfirm
        && result.status === "confirmed"
        && (!state.calibrationAmbiguousSide || state.calibrationSideResolved);
      const records = clickRecords();
      state.calibrationEstimate = {
        status: confirmed ? "confirmed" : "predicted",
        message: allowConfirm
          ? result.message
          : `Automatic match is uncertain · ${result.inlier_count}/${result.pair_count} RANSAC inliers. Adjust a point to confirm.`,
        collected_points: state.clickedPoints.length,
        required_points: 4,
        confidence: allowConfirm
          ? result.confidence
          : Math.min(
            result.confidence,
            Number.isFinite(previousEstimate.confidence)
              ? previousEstimate.confidence
              : result.confidence,
          ),
        homography: confirmed ? result.homography : null,
        request_seq: result.request_seq,
        click_ids: records.map((record) => record.clickId),
        points: records.map((record, index) => {
          const previous = previousPoints.get(record.clickId) || {};
          const isInlier = confirmed && resultInliers.get(record.clickId);
          return {
            ...previous,
            click_id: record.clickId,
            image_point: record.imageXY,
            pitch_point: record.pitchXY,
            landmark_id: state.selectedLandmarkIds[index] ?? null,
            source: record.source,
            status: isInlier ? "confirmed" : "predicted",
            confidence: isInlier ? result.confidence : 0,
          };
        }),
      };
    }

    async function requestAutoCalibrationMatch() {
      const count = state.clickedPoints.length;
      ensureClickIds();
      const records = clickRecords();
      const manualCount = records.filter((record) => record.isManualLocked).length;
      if (count < 5 && manualCount < 4) {
        cancelActiveRequest();
        const remaining = Math.max(0, 5 - count);
        state.calibrationEstimate = {
          status: "collecting",
          message: count < 4
            ? `Click ${5} visible pitch landmarks (${count}/5); ${remaining} more needed.`
            : "Four points collected; add a fifth visible landmark before matching.",
          collected_points: count,
          required_points: 5,
          confidence: 0,
          homography: null,
          points: records.map((record, index) => ({
            click_id: record.clickId,
            image_point: record.imageXY,
            pitch_point: record.isManualLocked ? record.pitchXY : null,
            landmark_id: state.selectedLandmarkIds[index] ?? null,
            source: record.source,
            status: "predicted",
            confidence: 0,
          })),
        };
        updateUI();
        callbacks.drawPitchFrame(null);
        callbacks.saveSessionJob();
        return;
      }

      const job = callbacks.getCurrentJob();
      if (!job) return;
      const dimensions = callbacks.getPitchDimensions();
      if (!dimensions) {
        callbacks.setStatus("Enter valid pitch dimensions before matching calibration points.", "error");
        return;
      }
      const { requestId, controller } = beginRequest();
      const submittedRecords = clickRecords();
      const lockedPairs = submittedRecords
        .filter((record) => record.isManualLocked)
        .map((record) => ({
          click_id: record.clickId,
          image_point: record.imageXY,
          pitch_point: record.pitchXY,
          pitch_length_m: dimensions.pitchLength,
          pitch_width_m: dimensions.pitchWidth,
        }));
      state.calibrationRequestInProgress = true;
      updateUI();
      try {
        const response = await fetch(`/api/calibration/auto/${job.job_id}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image_points: submittedRecords.map((record) => record.imageXY),
            click_ids: submittedRecords.map((record) => record.clickId),
            locked_pairs: lockedPairs,
            client_id: state.calibrationClientId || "calibration-ui",
            request_seq: requestId,
            flip_half: Boolean(state.calibrationFlipHalf),
            side_resolved: Boolean(state.calibrationSideResolved),
            anchor_time_sec: state.anchorTimeSec,
            pitch_length_m: dimensions.pitchLength,
            pitch_width_m: dimensions.pitchWidth,
          }),
          signal: controller.signal,
        });
        if (!response.ok) throw new Error(await readErrorDetail(response));

        const estimate = await response.json();
        if (requestId !== state.calibrationRequestSequence) return;
        if (estimate.request_seq !== undefined && estimate.request_seq !== requestId) return;
        estimate.points = mergeAutoEstimatesWithManualOverrides(
          estimate.points || [],
          submittedRecords,
        );
        state.calibrationEstimate = estimate;
        state.calibrationAmbiguousSide = Boolean(estimate.ambiguous_side);
        syncPitchPoints();
        state.activeCalibrationAbortController = null;
        state.calibrationRequestInProgress = false;
        updateUI();
        callbacks.drawPitchFrame(null);
        callbacks.saveSessionJob();
        callbacks.setStatus(
          estimate.message || "Calibration points checked.",
          estimate.status === "confirmed" ? "done" : "working",
        );
        if (hasCompletePairs()) {
          await validateCalibrationPairs(
            submittedRecords.some((record) => record.isManualLocked)
              || estimate.status === "confirmed",
          );
        }
      } catch (error) {
        if (error.name === "AbortError") return;
        if (requestId !== state.calibrationRequestSequence) return;
        state.activeCalibrationAbortController = null;
        state.calibrationRequestInProgress = false;
        state.calibrationEstimate = {
          status: "collecting",
          message: `Pitch matching is temporarily unavailable: ${error.message}`,
          collected_points: count,
          required_points: 4,
          confidence: 0,
          homography: null,
          points: mergeAutoEstimatesWithManualOverrides([], submittedRecords),
        };
        syncPitchPoints();
        updateUI();
        callbacks.drawPitchFrame(null);
        callbacks.setStatus(state.calibrationEstimate.message, "working");
      } finally {
        if (requestId === state.calibrationRequestSequence) {
          state.activeCalibrationAbortController = null;
        }
      }
    }

    function finishRadarCalibrationPointer(event) {
      if (event.pointerId !== state.calibrationPointerId) return;
      const pointIndex = state.draggingCalibrationPointIndex;
      const moved = state.calibrationDragMoved;
      if (elements.radarCanvas.hasPointerCapture(event.pointerId)) {
        elements.radarCanvas.releasePointerCapture(event.pointerId);
      }
      state.calibrationPointerId = null;
      state.draggingCalibrationPointIndex = null;
      state.calibrationDragStart = null;
      state.calibrationDragMoved = false;
      if (pointIndex === null) return;

      if (moved) {
        callbacks.saveSessionJob();
        void requestAutoCalibrationMatch();
      } else {
        state.calibrationEstimate = {
          ...(state.calibrationEstimate || {}),
          message: `Point ${pointIndex + 1} selected. Drag it or click its new radar position.`,
        };
        updateUI();
        callbacks.saveSessionJob();
      }
    }

    function handleRadarPointerDown(event) {
      if (!state.calibrating || event.button !== 0) return;
      const pitchPoint = pitchPointFromRadarEvent(event);
      if (!pitchPoint) return;
      const hitIndex = findCalibrationPointAt(event);
      const pointIndex = hitIndex === null ? state.activeCalibrationPointIndex : hitIndex;
      if (pointIndex === null || pointIndex >= state.clickedPoints.length) {
        callbacks.setStatus("Click a point on the video first.", "working");
        return;
      }

      event.preventDefault();
      state.activeCalibrationPointIndex = pointIndex;
      state.draggingCalibrationPointIndex = pointIndex;
      state.calibrationPointerId = event.pointerId;
      state.calibrationDragStart = { x: event.clientX, y: event.clientY };
      state.calibrationDragMoved = hitIndex === null;
      elements.radarCanvas.setPointerCapture(event.pointerId);
      if (hitIndex === null) moveCalibrationPitchPoint(pointIndex, pitchPoint);
      updateUI();
      callbacks.drawPitchFrame(null);
    }

    function handleRadarPointerMove(event) {
      if (
        !state.calibrating
        || event.pointerId !== state.calibrationPointerId
        || state.draggingCalibrationPointIndex === null
      ) return;
      const dx = event.clientX - state.calibrationDragStart.x;
      const dy = event.clientY - state.calibrationDragStart.y;
      if (dx * dx + dy * dy > 9) state.calibrationDragMoved = true;
      const pitchPoint = pitchPointFromRadarEvent(event);
      if (pitchPoint) {
        moveCalibrationPitchPoint(state.draggingCalibrationPointIndex, pitchPoint);
      }
    }

    function handleVideoClick(event) {
      const job = callbacks.getCurrentJob();
      if (!job) return;
      if (!state.calibrating) {
        callbacks.selectPlayerFromVideo(event);
        return;
      }

      const rect = elements.arCanvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const scaleX = job.width / rect.width;
      const scaleY = job.height / rect.height;
      addVideoPoint([
        Math.round((event.clientX - rect.left) * scaleX),
        Math.round((event.clientY - rect.top) * scaleY),
      ]);
    }

    function addVideoPoint(imagePoint) {
      ensureClickIds();
      state.clickedPoints.push(imagePoint.slice());
      state.clickIds.push(newClickId());
      state.selectedPitchPoints.push(null);
      state.selectedLandmarkIds.push(null);
      state.activeCalibrationPointIndex = state.clickedPoints.length - 1;
      updateUI();
      callbacks.drawPitchFrame(null);
      return requestAutoCalibrationMatch();
    }

    function bindEvents() {
      elements.calibBtn.addEventListener("click", startCalibration);
      elements.calibApplyBtn.addEventListener("click", finishCalibration);
      elements.calibUndoBtn.addEventListener("click", undo);
      elements.calibFlipHalfBtn?.addEventListener("click", () => {
        state.calibrationFlipHalf = !state.calibrationFlipHalf;
        state.calibrationSideResolved = true;
        void requestAutoCalibrationMatch();
      });
      elements.calibCancelBtn.addEventListener("click", () => {
        exit(false);
        callbacks.setStatus("Calibration cancelled", "idle");
      });
      elements.radarCanvas.addEventListener("pointerdown", handleRadarPointerDown);
      elements.radarCanvas.addEventListener("pointermove", handleRadarPointerMove);
      elements.radarCanvas.addEventListener("pointerup", finishRadarCalibrationPointer);
      elements.radarCanvas.addEventListener("pointercancel", finishRadarCalibrationPointer);
      elements.radarCanvas.addEventListener("click", (event) => {
        if (state.calibrating) {
          event.preventDefault();
          return;
        }
        callbacks.selectPlayerFromRadar(event);
      });
      elements.arCanvas.addEventListener("click", handleVideoClick);
    }

    function readErrorDetail(response) {
      return response.json()
        .then((error) => error?.detail || response.statusText || `HTTP ${response.status}`)
        .catch(() => response.statusText || `HTTP ${response.status}`);
    }

    return {
      bindEvents,
      drawVideoOverlay,
      drawPitchOverlay,
      exit,
      hasCompletePairs,
      addVideoPoint,
      syncPitchPoints,
      updateUI,
      validatePairs: validateCalibrationPairs,
    };
  }

  return {
    buildCalibrationLandmarks,
    createPitchCalibrationController,
    mergeAutoEstimatesWithManualOverrides,
  };
});
