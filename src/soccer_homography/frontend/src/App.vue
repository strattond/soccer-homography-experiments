<template>
  <div class="app-shell">
    <header class="topbar">
      <div>
        <h1>Soccer Homography</h1>
        <p>Shared video calibration and tracking workspace</p>
      </div>
      <div class="top-actions">
        <ClipSelector v-model=" appState.selectedClipId " :clips=" appState.clips " :loading=" appState.status.loadingClip "
          :error=" appState.status.error " @load=" loadSelectedClip " />
        <button class="secondary" :disabled=" !appState.status.ready " @click=" refreshState ">Refresh</button>
        <button class="secondary" @click=" signOut ">Sign out</button>
      </div>
    </header>

    <main>
      <p v-if=" noticeText " class="notice visible" :class=" noticeKind " role="status" aria-live="polite">{{ noticeText }}
      </p>
      <p v-if=" appState.status.error " class="notice visible error" role="alert">{{ appState.status.error }}</p>

      <PlaybackControls :frame=" appState.playback.frame " :max-frame=" maxFrame " :range-start=" rangeStart "
        :range-end=" rangeEnd " :has-video=" hasVideo " :playing=" playing " :include-heatmap=" includeHeatmap "
        :full-clip-range=" fullClipRange " @seek=" seekFrame " @update:range-start="rangeStart = clampFrame( $event )"
        @update:range-end="rangeEnd = clampFrame( $event )" @update:include-heatmap="includeHeatmap = $event"
        @update:full-clip-range="fullClipRange = $event" @detect-range=" startDetection "
        @detect-frame=" detectCurrentFrame " @track-range=" startTracking " @collect-crops=" collectCrops "
        @heatmap=" buildHeatmaps " @delete-tracks=" deleteTracks " @play=" playHomography " @stop=" stopPlayback "
        @export=" exportHomography " />

      <JobPanel :status-text=" jobStatusText " :total=" job?.total ?? 0 " :completed=" job?.completed ?? 0 "
        :active=" jobIsActive " :cancelling=" job?.status === 'cancelling' " :logs=" logs " @cancel=" cancelJob "
        @refresh-logs=" refreshLogs " @clear-logs="logs = []" @logs-toggle="logsOpen = $event" />
      <a v-if=" exportUrl " class="file-button secondary export-download" :href=" exportUrl ">{{ exportLabel }}</a>

      <section class="workspace-grid">
        <div class="visual-column">
          <section class="panel">
            <div class="section-title video-section-title">
              <h2>Video frame</h2>
              <span>{{ videoLabel }}</span>
            </div>
            <FrameViewer v-if=" snapshot?.video_info " :key=" snapshot.clip_id ?? 'no-clip' " :snapshot=" snapshot "
              :frame=" requestedFrame " :selected-track-id=" appState.selection.selectedTrackId " :hough-lines=" houghLines "
              :pending-image-point=" appState.calibration.pendingImagePoint " calibration-mode
              @frame-loaded=" onFrameLoaded " @frame-load-error=" onFrameLoadError "
              @image-point-selected=" selectImagePoint " @calibration-point-moved=" moveImagePoint "
              @calibration-point-delete=" deleteCalibrationPoint " />
            <div v-else class="empty-frame">Load a clip to begin.</div>
            <p class="hint">Click to select an image point, then its pitch location. Press Escape to cancel a pending
              point. Drag calibration markers to adjust them; right-click a marker to remove it. Zoom with the wheel or
              controls; pan with Shift+drag or the middle mouse button.</p>
            <Timeline :total-frames=" video?.frames ?? 0 " :current-frame=" appState.playback.frame "
              :processed-ranges=" appState.playback.processedRanges " :track=" selectedTrack " @seek=" seekFrame "
              @navigate-segment=" navigateSegment " @split-segment=" splitSegment " />
          </section>

          <CalibrationPanel :snapshot=" snapshot " :pending-image-point=" appState.calibration.pendingImagePoint "
            :fit-all=" settings.image.fitAllHomographyPoints " @update:fit-all=" updateFitAll "
            @world-point-selected=" selectWorldPoint " @point-moved=" moveWorldPoint "
            @point-removed=" deleteCalibrationPoint " @compute=" computeHomography " @save=" saveHomography "
            @export=" exportCalibration " @import=" importCalibration " />

          <RadarView :snapshot=" snapshot " :selected-track-id=" appState.selection.selectedTrackId "
            :heatmap-src=" heatmapUrl ">
            <template #controls>
              <select v-model=" heatmapRole " aria-label="Heatmap role">
                <option v-for=" role in roles " :key=" role " :value=" role ">{{ friendly( role ) }}</option>
              </select>
            </template>
          </RadarView>
        </div>

        <div class="data-column">
          <TrackList :tracks=" appState.tracks " :participants=" appState.participants "
            :selected-track-id=" appState.selection.selectedTrackId " :person-id=" assignmentPersonId " :crops=" crops "
            :identification=" identification " @select=" selectTrack " @update:person-id="assignmentPersonId = $event"
            @assign-person=" assignPerson " @identify=" identifyTrack " @apply-role=" applySuggestedRole " />
          <SettingsPanel :settings=" settings " @update:settings="settings = $event" @settings-changed=" saveOptions "
            @save-options=" saveOptions " @save-prompt=" savePrompt " />
          <ParticipantList :participants=" appState.participants " @update-role=" updateParticipantRole "
            @add-generic=" addGenericParticipants " />
          <PlotPanel :frames=" plotFrames " :range-start=" rangeStart " :range-end=" rangeEnd "
            :selected-track-id=" appState.selection.selectedTrackId " />
        </div>
      </section>

      <MaintenancePanel @clips-changed=" refreshClips " />
    </main>
  </div>
</template>

<script setup lang="ts">
  import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
  import { fetchAppState, requestJson, startLoadClip } from "./api";
  import CalibrationPanel from "./components/CalibrationPanel.vue";
  import ClipSelector from "./components/ClipSelector.vue";
  import FrameViewer from "./components/FrameViewer.vue";
  import JobPanel from "./components/JobPanel.vue";
  import MaintenancePanel from "./components/MaintenancePanel.vue";
  import ParticipantList from "./components/ParticipantList.vue";
  import PlaybackControls from "./components/PlaybackControls.vue";
  import PlotPanel from "./components/PlotPanel.vue";
  import RadarView from "./components/RadarView.vue";
  import SettingsPanel from "./components/SettingsPanel.vue";
  import Timeline from "./components/Timeline.vue";
  import TrackList from "./components/TrackList.vue";
  import { appState, applyAppSnapshot, applyFrameSnapshot, initializeFrontend, refreshClips } from "./state";
  import type {
    AppSnapshot,
    CropItem,
    IdentificationResult,
    ImageOptions,
    ParticipationRole,
    PlotFrame,
    Point2D,
    SettingsDraft,
    TrackSnapshot,
  } from "./types";
  import type { ProvidedFrame } from "./frameProvider";

  interface JobStatus {
    id: string;
    kind: string;
    status: "running" | "cancelling" | "completed" | "failed" | "cancelled";
    total: number;
    completed: number;
    error?: string | null;
    result?: { role?: string | null; votes?: Record<string, number>; track_id?: number; filename?: string } | null;
  }

  const roles: ParticipationRole[] = [ "home_player", "home_goalkeeper", "away_player", "away_goalkeeper", "referee", "unknown" ];
  const snapshot = computed( () => appState.snapshot );
  const video = computed( () => appState.videoMetadata );
  const hasVideo = computed( () => video.value !== null );
  const maxFrame = computed( () => Math.max( 0, ( video.value?.frames ?? 1 ) - 1 ) );
  const selectedTrack = computed( () => appState.tracks.find( ( track ) => track.id === appState.selection.selectedTrackId ) ?? null );
  const videoLabel = computed( () => {
    if ( !snapshot.value?.video_info ) return "Load a clip to begin";
    const info = snapshot.value.video_info;
    return `${ snapshot.value.video ?? "" } · ${ info.width }×${ info.height } · ${ info.fps } fps · ${ info.frames } frames`;
  } );
  const heatmapUrl = computed( () => `/api/heatmaps/${ heatmapRole.value }.png?ts=${ heatmapVersion.value }` );
  const jobIsActive = computed( () => job.value?.status === "running" || job.value?.status === "cancelling" );
  const jobStatusText = computed( () => {
    if ( !job.value ) return "No background job";
    const suffix = job.value.error ? `: ${ job.value.error }` : "";
    return `${ friendly( job.value.kind ) } · ${ job.value.status }${ suffix }`;
  } );

  const requestedFrame = ref( 0 );
  const rangeStart = ref( 0 );
  const rangeEnd = ref( 0 );
  const playing = ref( false );
  const includeHeatmap = ref( true );
  const fullClipRange = ref( false );
  const assignmentPersonId = ref<number | null>( null );
  const settings = ref<SettingsDraft>( {
    image: {
      showHough: false,
      showProjectedField: true,
      fitAllHomographyPoints: false,
      preBlur: true,
      removeSky: true,
      edgeEnhance: true,
      closeEdges: true,
      edgeType: "Canny",
      lineType: "LineSegmentDetector",
    },
    detectorProfile: "balanced",
    smoother: "Kalman",
    cropsPerSegment: 6,
    identificationModel: "CLIP",
    identificationPrompt: "",
  } );
  const houghLines = ref<[ number, number, number, number ][]>( [] );
  const plotFrames = ref<PlotFrame[]>( [] );
  const crops = ref<CropItem[]>( [] );
  const identification = ref<IdentificationResult | null>( null );
  const job = ref<JobStatus | null>( null );
  const logs = ref<string[]>( [] );
  const logsOpen = ref( false );
  const latestLogId = ref( 0 );
  const heatmapRole = ref<ParticipationRole>( "home_player" );
  const heatmapVersion = ref( Date.now() );
  const exportUrl = ref( "" );
  const exportLabel = ref( "" );
  const noticeText = ref( "" );
  const noticeKind = ref<"success" | "error">( "success" );
  let noticeTimer = 0;
  let jobSocket: WebSocket | null = null;
  let logPollTimer = 0;
  let houghController: AbortController | null = null;
  let seekTimer = 0;
  let plotTimer = 0;
  let playbackController: AbortController | null = null;
  let lastHandledJobId: string | null = null;
  const frameWaiters = new Map<number, { resolve: () => void; reject: ( error: Error ) => void; timer: number }>();
  const displayedFrame = ref<number | null>( null );

  watch(
    () => appState.selection.selectedTrackId,
    ( trackId ) => {
      const track = appState.tracks.find( ( item ) => item.id === trackId );
      assignmentPersonId.value = track?.person_id ?? null;
      if ( trackId === null ) {
        crops.value = [];
        plotFrames.value = [];
        identification.value = null;
      } else {
        void loadTrackDetails( trackId );
      }
    },
  );

  watch(
    () => [ rangeStart.value, rangeEnd.value, appState.selection.selectedTrackId ] as const,
    () => {
      window.clearTimeout( plotTimer );
      plotTimer = window.setTimeout( () => void loadPlot(), 120 );
    },
  );

  watch(
    () => [ appState.playback.frame, settings.value.image.showHough ] as const,
    ( [ frame, showHough ] ) => {
      houghController?.abort();
      houghLines.value = [];
      if ( !showHough || !hasVideo.value ) return;
      const controller = new AbortController();
      houghController = controller;
      void requestJson<{ lines: [ number, number, number, number ][] }>( `/api/options/hough/${ frame }`, { signal: controller.signal } )
        .then( ( result ) => {
          if ( !controller.signal.aborted ) houghLines.value = result.lines;
        } )
        .catch( ( error: unknown ) => {
          if ( !controller.signal.aborted ) showNotice( errorMessage( error ), "error" );
        } );
    },
  );

  function friendly( value: string ): string {
    return value.replaceAll( "_", " " ).replace( /\b\w/g, ( letter ) => letter.toUpperCase() );
  }

  function showNotice( message: string, kind: "success" | "error" = "success" ): void {
    noticeText.value = message;
    noticeKind.value = kind;
    window.clearTimeout( noticeTimer );
    if ( kind === "success" ) noticeTimer = window.setTimeout( () => { noticeText.value = ""; }, 4500 );
  }

  function errorMessage( error: unknown ): string {
    return error instanceof Error ? error.message : String( error );
  }

  async function perform( action: () => Promise<void> ): Promise<void> {
    try {
      await action();
    } catch ( error ) {
      showNotice( errorMessage( error ), "error" );
    }
  }

  function applySnapshot( response: AppSnapshot | { state: AppSnapshot } ): AppSnapshot {
    const next = "state" in response ? response.state : response;
    applyAppSnapshot( next );
    return next;
  }

  function syncSettings( next: AppSnapshot ): void {
    const model = next.options.model;
    settings.value = {
      image: { ...next.options.image },
      detectorProfile: model.size === "x" ? "quality" : model.imgSz[ 0 ] <= 320 ? "fast" : "balanced",
      smoother: next.options.smoother,
      cropsPerSegment: model.cropsPerSegment,
      identificationModel: model.identificationModel,
      identificationPrompt: settings.value.identificationPrompt,
    };
  }

  async function initialize(): Promise<void> {
    const initial = await initializeFrontend();
    requestedFrame.value = initial.frame;
    rangeEnd.value = Math.max( 0, ( initial.video_info?.frames ?? 1 ) - 1 );
    syncSettings( initial );
    const prompt = await requestJson<{ prompt: string }>( "/api/identification-prompt" );
    settings.value.identificationPrompt = prompt.prompt;
    // Opening the stream also replays the current job snapshot, so it is safe
    // to subscribe first without any initial poll.
    openJobStream();
  }

  function openJobStream(): void {
    jobSocket?.close();
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket( `${ protocol }//${ location.host }/ws/jobs` );
    jobSocket = null;
    socket.onmessage = ( event: MessageEvent ) => {
      let payload: unknown;
      try {
        payload = JSON.parse( event.data );
      } catch {
        return;
      }
      if ( payload && typeof payload === "object" && "job" in payload ) {
        void handleJobUpdate( ( payload as { job: JobStatus } ).job ?? null );
      }
    };
    // Reconnect when the server restarts so the UI keeps receiving job updates.
    socket.onclose = () => window.setTimeout( openJobStream, 2000 );
    socket.onerror = () => socket.close();
  }

  async function handleJobUpdate( next: JobStatus | null ): Promise<void> {
    job.value = next;
    if ( next && next.status !== "running" && next.status !== "cancelling" && lastHandledJobId !== next.id ) {
      lastHandledJobId = next.id;
      showNotice(
        next.kind === "crops" ? "Crops ready for Track " + appState.selection.selectedTrackId : next.kind.startsWith( "clip-load" ) ? `Clip ${ next.kind.split( "/" )[ 1 ] } loaded.` : "Background job finished: " + next.kind,
        next.status === "completed" ? "success" : "error"
      );
      if ( next.status === "completed" && next.kind.startsWith( "clip-load" ) ) {
        await finalizeLoadedClip();
      }
      await handleFinishedJob( next );
    }
  }

  async function refreshState(): Promise<void> {
    const next = await fetchAppState();
    applyAppSnapshot( next );
    requestedFrame.value = next.frame;
    syncSettings( next );
    showNotice( "Workspace refreshed." );
  }

  async function loadSelectedClip(): Promise<void> {
    const clipId = appState.selectedClipId;
    if ( clipId === null ) {
      appState.status.error = "Choose a registered clip first.";
      return;
    }
    appState.status.loadingClip = true;
    appState.status.error = "";
    try {
      // The route returns immediately (202); completion is pushed on the job
      // stream and handled by finalizeLoadedClip when this job finishes.
      await startLoadClip( clipId );
      return;
    } catch ( error ) {
      appState.status.error = errorMessage( error );
      showNotice( errorMessage( error ), "error" );
    } finally {
      appState.status.loadingClip = false;
    }
  }

  // Called when the clip-load job finished so the UI reflects the new workspace.
  async function finalizeLoadedClip(): Promise<void> {
    await refreshState();
    const next = await fetchAppState();
    applyAppSnapshot( next );
    syncSettings( next );
    appState.selection.selectedTrackId = null;
    appState.calibration.pendingImagePoint = null;
    requestedFrame.value = 0;
    displayedFrame.value = null;
    rangeStart.value = 0;
    rangeEnd.value = Math.max( 0, ( next.video_info?.frames ?? 1 ) - 1 );
  }

  function clampFrame( frame: number ): number {
    return Math.max( 0, Math.min( maxFrame.value, Math.round( Number.isFinite( frame ) ? frame : 0 ) ) );
  }

  function seekFrame( frame: number ): void {
    const target = clampFrame( frame );
    window.clearTimeout( seekTimer );
    seekTimer = window.setTimeout( () => { requestedFrame.value = target; }, 120 );
  }

  function resolveFrameWaiter( frame: number ): void {
    const waiter = frameWaiters.get( frame );
    if ( !waiter ) return;
    window.clearTimeout( waiter.timer );
    frameWaiters.delete( frame );
    waiter.resolve();
  }

  function rejectFrameWaiter( frame: number, error: Error ): void {
    const waiter = frameWaiters.get( frame );
    if ( !waiter ) return;
    window.clearTimeout( waiter.timer );
    frameWaiters.delete( frame );
    waiter.reject( error );
  }

  function waitForFrame( frame: number ): Promise<void> {
    if ( displayedFrame.value === frame ) return Promise.resolve();
    return new Promise( ( resolve, reject ) => {
      const timer = window.setTimeout( () => {
        frameWaiters.delete( frame );
        reject( new Error( `Timed out loading frame ${ frame }.` ) );
      }, 15000 );
      frameWaiters.set( frame, { resolve, reject, timer } );
      requestedFrame.value = frame;
    } );
  }

  function onFrameLoaded( frame: ProvidedFrame ): void {
    applyFrameSnapshot( frame.state );
    displayedFrame.value = frame.frame;
    resolveFrameWaiter( frame.frame );
    const track = selectedTrack.value;
    assignmentPersonId.value = track?.person_id ?? null;
  }

  function onFrameLoadError( message: string ): void {
    rejectFrameWaiter( requestedFrame.value, new Error( message ) );
    showNotice( message, "error" );
  }

  function setPendingPoint( point: Point2D | null ): void {
    appState.calibration.pendingImagePoint = point;
  }

  function selectImagePoint( point: Point2D ): void {
    setPendingPoint( point );
    showNotice( "Image point selected; click its pitch location." );
  }

  async function selectWorldPoint( point: Point2D ): Promise<void> {
    const image = appState.calibration.pendingImagePoint;
    if ( !image ) {
      showNotice( "Select a matching image point first.", "error" );
      return;
    }
    await perform( async () => {
      applySnapshot( await requestJson<AppSnapshot>( "/api/calibration/points", {
        method: "POST",
        body: JSON.stringify( { image, world: point } ),
      } ) );
      setPendingPoint( null );
    } );
  }

  async function updateCalibrationPoint( index: number, coordinate: "image" | "world", point: Point2D ): Promise<void> {
    await perform( async () => {
      applySnapshot( await requestJson<AppSnapshot>( `/api/calibration/points/${ index }`, {
        method: "PATCH",
        body: JSON.stringify( { coordinate, point } ),
      } ) );
    } );
  }

  function moveImagePoint( payload: { index: number; point: Point2D } ): Promise<void> {
    return updateCalibrationPoint( payload.index, "image", payload.point );
  }

  function moveWorldPoint( index: number, point: Point2D ): Promise<void> {
    return updateCalibrationPoint( index, "world", point );
  }

  async function deleteCalibrationPoint( index: number ): Promise<void> {
    await perform( async () => {
      applySnapshot( await requestJson<AppSnapshot>( `/api/calibration/points/${ index }`, { method: "DELETE" } ) );
      setPendingPoint( null );
    } );
  }

  async function computeHomography( fitAll: boolean ): Promise<void> {
    await perform( async () => {
      applySnapshot( await requestJson<AppSnapshot>( "/api/calibration/compute", {
        method: "POST",
        body: JSON.stringify( { fit_all: fitAll } ),
      } ) );
      showNotice( "Homography recomputed." );
    } );
  }

  function updateFitAll( value: boolean ): void {
    settings.value.image.fitAllHomographyPoints = value;
    void computeHomography( value );
  }

  async function saveHomography(): Promise<void> {
    await perform( async () => {
      const result = await requestJson<{ homography_id: number }>( "/api/calibration/save", { method: "POST", body: "{}" } );
      showNotice( `Saved homography ${ result.homography_id }.` );
    } );
  }

  function exportCalibration(): void {
    window.open( "/api/calibration/export", "_blank", "noopener" );
  }

  async function importCalibration( file: File ): Promise<void> {
    await perform( async () => {
      const homography: unknown = JSON.parse( await file.text() );
      const result = await requestJson<{ homography_id: number; state: AppSnapshot }>( "/api/calibration/import", {
        method: "POST",
        body: JSON.stringify( { homography } ),
      } );
      applySnapshot( result );
      showNotice( `Imported and saved homography ${ result.homography_id }.` );
    } );
  }

  async function selectTrack( trackId: number | null ): Promise<void> {
    appState.selection.selectedTrackId = trackId;
  }

  async function loadTrackDetails( trackId: number ): Promise<void> {
    await perform( async () => {
      const cropResult = await requestJson<{ crops: CropItem[] }>( `/api/crops?track_id=${ trackId }` );
      if ( appState.selection.selectedTrackId !== trackId ) return;
      crops.value = cropResult.crops ?? [];
      await loadPlot();
    } );
  }

  async function loadPlot(): Promise<void> {
    const trackId = appState.selection.selectedTrackId;
    if ( trackId === null ) {
      plotFrames.value = [];
      return;
    }
    const result = await requestJson<{ frames: PlotFrame[] }>( `/api/plots/${ trackId }` );
    if ( appState.selection.selectedTrackId === trackId ) plotFrames.value = result.frames;
  }

  async function assignPerson(): Promise<void> {
    const trackId = appState.selection.selectedTrackId;
    if ( trackId === null ) {
      showNotice( "Select a track first.", "error" );
      return;
    }
    await perform( async () => {
      applySnapshot( await requestJson<AppSnapshot>( `/api/tracks/${ trackId }/person`, {
        method: "POST",
        body: JSON.stringify( { frame: appState.playback.frame, person_id: assignmentPersonId.value } ),
      } ) );
      showNotice( "Participant assigned to segment." );
    } );
  }

  async function splitSegment(): Promise<void> {
    const trackId = appState.selection.selectedTrackId;
    if ( trackId === null ) {
      showNotice( "Select a track first.", "error" );
      return;
    }
    await perform( async () => {
      applySnapshot( await requestJson<AppSnapshot>( `/api/tracks/${ trackId }/split`, {
        method: "POST",
        body: JSON.stringify( { frame: appState.playback.frame } ),
      } ) );
      showNotice( "Track segment split." );
    } );
  }

  function navigateSegment( direction: -1 | 1 ): void {
    const segments = selectedTrack.value?.segments ?? [];
    const frame = appState.playback.frame;
    const index = segments.findIndex( ( segment ) => frame >= segment.frame_start && frame <= segment.frame_end );
    const nextIndex = index < 0
      ? ( direction > 0 ? 0 : segments.length - 1 )
      : index + direction;
    const next = segments[ nextIndex ];
    if ( next ) seekFrame( next.frame_start );
  }

  async function updateParticipantRole( personId: number, role: ParticipationRole ): Promise<void> {
    await perform( async () => {
      applySnapshot( await requestJson<AppSnapshot>( `/api/participants/${ personId }`, {
        method: "PATCH",
        body: JSON.stringify( { role } ),
      } ) );
      showNotice( "Participant role updated." );
    } );
  }

  async function addGenericParticipants(): Promise<void> {
    await perform( async () => {
      const result = await requestJson<{ added: number; state: AppSnapshot }>( "/api/participants/generic", {
        method: "POST",
        body: "{}",
      } );
      applySnapshot( result );
      showNotice( `${ result.added } generic participants assigned.` );
    } );
  }

  async function identifyTrack( model: "CLIP" | "VLM", segmentStart?: number | null ): Promise<void> {
    const trackId = appState.selection.selectedTrackId;
    if ( trackId === null ) {
      showNotice( "Select a track first.", "error" );
      return;
    }
    await startJob( "/api/jobs/identification", {
      track_id: trackId,
      frame: appState.playback.frame,
      model,
      ...( segmentStart !== null && segmentStart !== undefined ? { segment_start: segmentStart } : {} ),
      ...( model === "VLM" ? { prompt: settings.value.identificationPrompt } : {} ),
    } );
  }

  async function applySuggestedRole( role: string ): Promise<void> {
    const trackId = identification.value?.track_id ?? appState.selection.selectedTrackId;
    if ( trackId === null ) return;
    await perform( async () => {
      const body: Record<string, unknown> = { role, frame: appState.playback.frame };
      if ( identification.value?.segment_start !== null && identification.value?.segment_start !== undefined ) {
        body.segment_start = identification.value.segment_start;
      }
      applySnapshot( await requestJson<AppSnapshot>( `/api/tracks/${ trackId }/identify-role`, {
        method: "POST",
        body: JSON.stringify( body ),
      } ) );
      showNotice( "Suggested role applied." );
    } );
  }

  async function saveOptions(): Promise<void> {
    await perform( async () => {
      const image: ImageOptions = { ...settings.value.image };
      const model = {
        detector_profile: settings.value.detectorProfile,
        smoother: settings.value.smoother,
        crops_per_segment: settings.value.cropsPerSegment,
        identification_model: settings.value.identificationModel,
        identification_prompt: settings.value.identificationPrompt,
      };
      const next = applySnapshot( await requestJson<AppSnapshot>( "/api/options", {
        method: "POST",
        body: JSON.stringify( { image, model } ),
      } ) );
      syncSettings( next );
      showNotice( "Options updated." );
    } );
  }

  async function savePrompt(): Promise<void> {
    await perform( async () => {
      await requestJson( "/api/identification-prompt", {
        method: "POST",
        body: JSON.stringify( { prompt: settings.value.identificationPrompt } ),
      } );
      showNotice( "Identification prompt saved." );
    } );
  }

  async function startJob( path: string, body: Record<string, unknown> = {} ): Promise<void> {
    await perform( async () => {
      const started = await requestJson<JobStatus>( path, { method: "POST", body: JSON.stringify( body ) } );
      job.value = started;
      lastHandledJobId = null;
      exportUrl.value = "";
      showNotice( `${ friendly( started.kind ) } started.` );
    } );
  }

  function startDetection(): Promise<void> {
    return startJob( "/api/jobs/detection", { start: rangeStart.value, end: rangeEnd.value } );
  }

  function detectCurrentFrame(): Promise<void> {
    return startJob( "/api/jobs/detection", { start: appState.playback.frame, end: appState.playback.frame } );
  }

  function startTracking(): Promise<void> {
    return startJob( "/api/jobs/tracking", { start: rangeStart.value, end: rangeEnd.value } );
  }

  function collectCrops(): Promise<void> {
    return startJob( "/api/jobs/crops", { max_crops: settings.value.cropsPerSegment } );
  }

  function buildHeatmaps(): Promise<void> {
    return startJob( "/api/jobs/heatmap" );
  }

  async function deleteTracks(): Promise<void> {
    if ( !window.confirm( "Delete track history, segments, parquet chunks and cached crops for the loaded clip?" ) ) return;
    await perform( async () => {
      await requestJson( "/api/tracks", { method: "DELETE" } );
      await refreshState();
      appState.selection.selectedTrackId = null;
      showNotice( "Tracks deleted." );
    } );
  }

  async function playHomography(): Promise<void> {
    if ( !video.value || playing.value ) return;
    const start = clampFrame( rangeStart.value );
    const end = clampFrame( rangeEnd.value );
    if ( start > end ) {
      showNotice( "Start frame must not exceed finish frame.", "error" );
      return;
    }
    playing.value = true;
    const controller = new AbortController();
    playbackController = controller;
    const fps = video.value.fps > 0 ? video.value.fps : 20;
    const frameDuration = 1000 / fps;
    let nextFrameAt = performance.now();
    try {
      for ( let frame = start; frame <= end && !controller.signal.aborted; frame += 1 ) {
        await waitForFrame( frame );
        nextFrameAt += frameDuration;
        const delay = Math.max( 0, nextFrameAt - performance.now() );
        if ( delay > 0 ) await new Promise<void>( ( resolve ) => window.setTimeout( resolve, delay ) );
      }
    } catch ( error ) {
      if ( !controller.signal.aborted ) showNotice( errorMessage( error ), "error" );
    } finally {
      playing.value = false;
      playbackController = null;
    }
  }

  function stopPlayback(): void {
    playbackController?.abort();
    for ( const [ frame, waiter ] of frameWaiters ) {
      window.clearTimeout( waiter.timer );
      waiter.reject( new DOMException( "Playback stopped.", "AbortError" ) );
      frameWaiters.delete( frame );
    }
  }

  function exportHomography( format: "mp4" | "gif" ): Promise<void> {
    return startJob( "/api/jobs/export", {
      format,
      start: rangeStart.value,
      end: rangeEnd.value,
      include_heatmap: includeHeatmap.value,
      full_clip_range: fullClipRange.value,
    } );
  }

  async function cancelJob(): Promise<void> {
    await perform( async () => {
      job.value = await requestJson<JobStatus>( "/api/jobs/cancel", { method: "POST", body: "{}" } );
    } );
  }

  async function refreshLogs( reset = false ): Promise<void> {
    await perform( async () => {
      if ( reset ) {
        latestLogId.value = 0;
        logs.value = [];
      }
      const result = await requestJson<{
        latest_id: number;
        records: Array<{ timestamp: string; level: string; logger: string; message: string }>;
      }>( `/api/logs?after=${ latestLogId.value }` );
      const lines = result.records.map( ( record ) =>
        `${ record.timestamp } ${ record.level.padEnd( 7 ) } ${ record.logger }: ${ record.message }` );
      logs.value = [ ...logs.value, ...lines ].slice( -300 );
      latestLogId.value = result.latest_id;
    } );
  }

  async function handleFinishedJob( finished: JobStatus ): Promise<void> {
    if ( finished.status === "failed" ) {
      showNotice( finished.error || `${ friendly( finished.kind ) } failed.`, "error" );
      return;
    }
    if ( finished.status === "cancelled" ) {
      showNotice( `${ friendly( finished.kind ) } cancelled.` );
      await refreshState();
      return;
    }
    if ( finished.kind === "identification" ) {
      identification.value = finished.result
        ? {
          role: finished.result.role ?? null,
          votes: finished.result.votes,
          track_id: finished.result.track_id,
          segment_start: ( finished.result as Record<string, unknown> ).segment_start,
        } as IdentificationResult
        : null;
    }
    showNotice( `${ friendly( finished.kind ) } completed.` );
    const next = await fetchAppState();
    applyAppSnapshot( next );
    if ( [ "crops", "identification" ].includes( finished.kind ) && appState.selection.selectedTrackId !== null ) {
      const result = await requestJson<{ crops: CropItem[] }>( `/api/crops?track_id=${ appState.selection.selectedTrackId }` );
      crops.value = result.crops;
    }
    if ( finished.kind === "heatmap" ) heatmapVersion.value = Date.now();
    if ( finished.kind === "export" && finished.result?.filename ) {
      exportUrl.value = `/api/exports/${ finished.id }`;
      exportLabel.value = `Download ${ finished.result.filename }`;
    }
  }

  async function signOut(): Promise<void> {
    await perform( async () => {
      await requestJson( "/logout", { method: "POST", body: "" } );
      window.location.assign( "/login" );
    } );
  }

  onMounted( () => {
    void initialize().catch( ( error: unknown ) => {
      appState.status.error = errorMessage( error );
    } );
    window.addEventListener( "keydown", onKeyDown );
    logPollTimer = window.setInterval( () => {
      if ( logsOpen.value ) void refreshLogs();
    }, 1000 );
  } );

  onBeforeUnmount( () => {
    window.removeEventListener( "keydown", onKeyDown );
    jobSocket?.close();
    window.clearInterval( logPollTimer );
    window.clearTimeout( noticeTimer );
    window.clearTimeout( seekTimer );
    window.clearTimeout( plotTimer );
    houghController?.abort();
    stopPlayback();
  } );

  function onKeyDown( event: KeyboardEvent ): void {
    if ( event.key === "Escape" && appState.calibration.pendingImagePoint ) {
      setPendingPoint( null );
      showNotice( "Pending calibration point cancelled." );
    }
  }
</script>

<style scoped>
  .app-shell {
    min-height: 100vh;
  }

  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
  }

  .top-actions {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.6rem;
    flex-wrap: wrap;
  }

  .clip-picker {
    display: flex;
    align-items: center;
    gap: 0.45rem;
  }

  .clip-picker select {
    max-width: 24rem;
  }

  .export-download {
    display: inline-block;
    margin: 0.4rem 0;
  }

  .empty-frame {
    display: grid;
    min-height: 18rem;
    place-items: center;
    color: var(--muted, #8f9dae);
    background: var(--surface, #101a23);
  }

  .hint {
    color: var(--muted, #8f9dae);
    font-size: 0.9rem;
  }

  @media (max-width: 54rem) {

    .topbar,
    .top-actions {
      align-items: flex-start;
    }
  }
</style>
