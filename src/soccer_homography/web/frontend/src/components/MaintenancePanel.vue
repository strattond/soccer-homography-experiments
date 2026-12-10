<template>
  <details class="panel maintenance-panel">
    <summary>
      <div class="panel-header">
        <div>
          <h2 id="maintenance-heading">Maintenance</h2>
          <p>Register source videos, organize matches and cameras, and manage clips and people.</p>
        </div>
        <button type="button" class="secondary" :disabled=" loading || busy " @click.stop=" loadMaintenance ">
          {{ loading ? "Loading..." : "Refresh" }}
        </button>
      </div>
    </summary>

    <p v-if=" errorMessage " class="message error" role="alert">{{ errorMessage }}</p>
    <p v-else-if=" noticeMessage " class="message" role="status">{{ noticeMessage }}</p>

    <div v-if=" loading && !maintenance " class="message" role="status">Loading maintenance data...</div>
    <template v-else>
      <div class="maintenance-grid">
        <section class="maintenance-section">
          <h3>Register video</h3>
          <form class="form-grid" @submit.prevent=" saveVideo ">
            <label>
              Server-side video file path
              <input v-model.trim=" videoFile " type="text" required>
            </label>
            <button type="submit" :disabled=" busy ">Add video</button>
          </form>
        </section>

        <section class="maintenance-section">
          <h3>Registered videos</h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Path</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for=" video in maintenance?.videos ?? [] " :key=" video.id ">
                  <td>{{ video.id }}</td>
                  <td>{{ video.file }}</td>
                  <td><button type="button" class="danger" :disabled=" busy " @click="removeVideo( video )">Remove</button>
                  </td>
                </tr>
                <tr v-if=" !maintenance?.videos.length ">
                  <td colspan="3" class="empty">No videos registered.</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section class="maintenance-section">
          <h3>{{ matchForm.id ? "Edit match" : "Register match" }}</h3>
          <form class="form-grid" @submit.prevent=" saveMatch ">
            <label>
              Date and time
              <input v-model=" matchForm.date " type="datetime-local">
            </label>
            <label>
              Home team
              <input v-model.trim=" matchForm.home " type="text" required>
            </label>
            <label>
              Away team
              <input v-model.trim=" matchForm.away " type="text" required>
            </label>
            <label>
              Division
              <input v-model.trim=" matchForm.division " type="text" required>
            </label>
            <div class="form-actions">
              <button type="submit" :disabled=" busy ">{{ matchForm.id ? "Save match" : "Add match" }}</button>
              <button v-if=" matchForm.id " type="button" class="secondary" :disabled=" busy " @click=" resetMatch ">Cancel
                edit</button>
            </div>
          </form>
        </section>

        <section class="maintenance-section">
          <h3>Registered matches</h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Date</th>
                  <th>Match</th>
                  <th>Division</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for=" match in maintenance?.matches ?? [] " :key=" match.id ">
                  <td>{{ match.id }}</td>
                  <td>{{ match.date }}</td>
                  <td>{{ match.home }} v {{ match.away }}</td>
                  <td>{{ match.division }}</td>
                  <td><button type="button" class="secondary" :disabled=" busy " @click="editMatch( match )">Edit</button>
                  </td>
                </tr>
                <tr v-if=" !maintenance?.matches.length ">
                  <td colspan="5" class="empty">No matches registered.</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section class="maintenance-section">
          <h3>{{ cameraForm.id ? "Edit camera" : "Register camera" }}</h3>
          <form class="form-grid" @submit.prevent=" saveCamera ">
            <label>
              Camera name
              <input v-model.trim=" cameraForm.name " type="text" required>
            </label>
            <div class="form-actions">
              <button type="submit" :disabled=" busy ">{{ cameraForm.id ? "Save camera" : "Add camera" }}</button>
              <button v-if=" cameraForm.id " type="button" class="secondary" :disabled=" busy " @click=" resetCamera ">Cancel
                edit</button>
            </div>
          </form>
        </section>

        <section class="maintenance-section">
          <h3>Registered cameras</h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Name</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for=" camera in maintenance?.cameras ?? [] " :key=" camera.id ">
                  <td>{{ camera.id }}</td>
                  <td>{{ camera.name }}</td>
                  <td><button type="button" class="secondary" :disabled=" busy " @click="editCamera( camera )">Edit</button>
                  </td>
                </tr>
                <tr v-if=" !maintenance?.cameras.length ">
                  <td colspan="3" class="empty">No cameras registered.</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <section class="maintenance-section">
          <h3>Add clips</h3>
          <form class="form-grid" @submit.prevent=" addClips ">
            <label>
              Videos (select one or more)
              <select v-model=" clipForm.videoIds " multiple size="5" required>
                <option v-for=" video in maintenance?.videos ?? [] " :key=" video.id " :value=" video.id ">
                  {{ video.id }}: {{ video.file }}
                </option>
              </select>
            </label>
            <label>
              Match
              <select v-model=" clipForm.matchId " required>
                <option :value=" 0 " disabled>Select a match</option>
                <option v-for=" match in maintenance?.matches ?? [] " :key=" match.id " :value=" match.id ">
                  {{ match.id }}: {{ match.date }} {{ match.home }} v {{ match.away }}
                </option>
              </select>
            </label>
            <label>
              Camera
              <select v-model=" clipForm.cameraId " required>
                <option :value=" 0 " disabled>Select a camera</option>
                <option v-for=" camera in maintenance?.cameras ?? [] " :key=" camera.id " :value=" camera.id ">
                  {{ camera.id }}: {{ camera.name }}
                </option>
              </select>
            </label>
            <button type="submit"
              :disabled=" busy || !maintenance?.videos.length || !maintenance?.matches.length || !maintenance?.cameras.length ">
              Add selected videos as clips
            </button>
          </form>
        </section>

        <section class="maintenance-section">
          <h3>Clips (filter and reorder)</h3>
          <div class="form-grid clip-filters">
            <label>
              Match
              <select v-model=" clipMatchFilter ">
                <option value="">All matches</option>
                <option v-for=" match in maintenance?.matches ?? [] " :key=" match.id " :value=" match.id ">
                  {{ match.id }}: {{ match.home }} v {{ match.away }}
                </option>
              </select>
            </label>
            <label>
              Camera
              <select v-model=" clipCameraFilter ">
                <option value="">All cameras</option>
                <option v-for=" camera in maintenance?.cameras ?? [] " :key=" camera.id " :value=" camera.id ">
                  {{ camera.id }}: {{ camera.name }}
                </option>
              </select>
            </label>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Sequence</th>
                  <th>Video · Match · Camera</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for=" ( clip, index ) in filteredClips " :key=" clip.id ">
                  <td>{{ clip.sequence }}</td>
                  <td>{{ clip.video }} · {{ clip.match }} · {{ clip.camera }}</td>
                  <td>
                    <div class="action-group">
                      <button type="button" class="secondary" :disabled=" !canReorder || busy || index === 0 "
                        @click="moveClip( index, -1 )">Up</button>
                      <button type="button" class="secondary"
                        :disabled=" !canReorder || busy || index === filteredClips.length - 1 "
                        @click="moveClip( index, 1 )">Down</button>
                    </div>
                  </td>
                </tr>
                <tr v-if=" !filteredClips.length ">
                  <td colspan="3" class="empty">No clips match these filters.</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p v-if=" !canReorder && maintenance?.clips.length " class="hint">Select one match and one camera to reorder
            clips.</p>
        </section>

        <section class="maintenance-section">
          <h3>Import Squadi match details</h3>
          <form class="form-grid" @submit.prevent=" importSquadi ">
            <label>
              matchDetails.json
              <input type="file" accept="application/json,.json" required @change="setSquadiFile( $event, 'details' )">
            </label>
            <label>
              results.json (optional)
              <input type="file" accept="application/json,.json" @change="setSquadiFile( $event, 'results' )">
            </label>
            <label>
              Division index
              <input v-model.number=" divisionIndex " type="number" min="0" step="1" required>
            </label>
            <button type="submit" :disabled=" busy || !squadiDetailsFile ">Import division</button>
          </form>
        </section>

        <section class="maintenance-section">
          <div class="section-header">
            <h3>People</h3>
            <button type="button" :disabled=" busy " @click=" createGenericPeople ">Create or verify generic people</button>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>First name</th>
                  <th>Last name</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for=" person in maintenance?.persons ?? [] " :key=" person.id ">
                  <td>{{ person.id }}</td>
                  <td>{{ person.first_name }}</td>
                  <td>{{ person.last_name }}</td>
                </tr>
                <tr v-if=" !maintenance?.persons.length ">
                  <td colspan="3" class="empty">No people registered.</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      </div>

    </template>
  </details>
</template>

<script setup lang="ts">
  import { computed, onMounted, reactive, ref } from "vue";
  import { requestJson } from "../api";

  interface MaintenanceVideo {
    id: number;
    file: string;
  }

  interface MaintenanceMatch {
    id: number;
    date: string;
    home: string;
    away: string;
    division: string;
  }

  interface MaintenanceCamera {
    id: number;
    name: string;
  }

  interface MaintenanceClip {
    id: number;
    video_id: number;
    match_id: number;
    camera_id: number;
    sequence: number;
    video: string;
    match: string;
    camera: string;
  }

  interface MaintenancePerson {
    id: number;
    first_name: string;
    last_name: string;
  }

  interface MaintenanceData {
    videos: MaintenanceVideo[];
    matches: MaintenanceMatch[];
    cameras: MaintenanceCamera[];
    clips: MaintenanceClip[];
    persons: MaintenancePerson[];
  }

  interface SquadiImportResult {
    matches_created: number;
    persons_created: number;
  }

  interface ClipAddResult {
    clips: Array<{ id: number; sequence: number }>;
    skipped: number;
  }

  const emit = defineEmits<{
    clipsChanged: [];
  }>();

  const maintenance = ref<MaintenanceData | null>( null );
  const loading = ref( false );
  const busy = ref( false );
  const errorMessage = ref( "" );
  const noticeMessage = ref( "" );
  const videoFile = ref( "" );
  const clipMatchFilter = ref<number | "">( "" );
  const clipCameraFilter = ref<number | "">( "" );
  const divisionIndex = ref( 0 );
  const squadiDetailsFile = ref<File | null>( null );
  const squadiResultsFile = ref<File | null>( null );

  const matchForm = reactive( {
    id: 0,
    date: "",
    home: "",
    away: "",
    division: "",
  } );

  const cameraForm = reactive( { id: 0, name: "" } );
  const clipForm = reactive( { videoIds: [] as number[], matchId: 0, cameraId: 0 } );

  const filteredClips = computed( () => {
    const clips = maintenance.value?.clips ?? [];
    return clips
      .filter( ( clip ) => ( clipMatchFilter.value === "" || clip.match_id === clipMatchFilter.value )
        && ( clipCameraFilter.value === "" || clip.camera_id === clipCameraFilter.value ) )
      .slice()
      .sort( ( left, right ) => left.sequence - right.sequence || left.id - right.id );
  } );

  const canReorder = computed( () => clipMatchFilter.value !== "" && clipCameraFilter.value !== "" );

  function getErrorMessage( error: unknown ): string {
    return error instanceof Error ? error.message : "The request failed.";
  }

  function clearMessages(): void {
    errorMessage.value = "";
    noticeMessage.value = "";
  }

  async function loadMaintenance(): Promise<void> {
    loading.value = true;
    errorMessage.value = "";
    try {
      maintenance.value = await requestJson<MaintenanceData>( "/api/maintenance" );
    } catch ( error ) {
      errorMessage.value = getErrorMessage( error );
    } finally {
      loading.value = false;
    }
  }

  async function runMutation( action: () => Promise<void> ): Promise<void> {
    busy.value = true;
    clearMessages();
    try {
      await action();
    } catch ( error ) {
      errorMessage.value = getErrorMessage( error );
    } finally {
      busy.value = false;
    }
  }

  async function saveVideo(): Promise<void> {
    await runMutation( async () => {
      await requestJson( "/api/maintenance/videos", {
        method: "POST",
        body: JSON.stringify( { file: videoFile.value } ),
      } );
      videoFile.value = "";
      await loadMaintenance();
      noticeMessage.value = "Video registered.";
    } );
  }

  async function removeVideo( video: MaintenanceVideo ): Promise<void> {
    if ( !window.confirm( `Remove registered video ${ video.id }?` ) ) return;
    await runMutation( async () => {
      await requestJson( `/api/maintenance/videos/${ video.id }`, { method: "DELETE" } );
      await loadMaintenance();
      noticeMessage.value = "Video removed.";
    } );
  }

  function resetMatch(): void {
    matchForm.id = 0;
    matchForm.date = "";
    matchForm.home = "";
    matchForm.away = "";
    matchForm.division = "";
  }

  function editMatch( match: MaintenanceMatch ): void {
    matchForm.id = match.id;
    matchForm.date = match.date ? match.date.replace( " ", "T" ).slice( 0, 16 ) : "";
    matchForm.home = match.home;
    matchForm.away = match.away;
    matchForm.division = match.division;
  }

  async function saveMatch(): Promise<void> {
    await runMutation( async () => {
      await requestJson( "/api/maintenance/matches", {
        method: "POST",
        body: JSON.stringify( { ...matchForm } ),
      } );
      resetMatch();
      await loadMaintenance();
      noticeMessage.value = "Match saved.";
    } );
  }

  function resetCamera(): void {
    cameraForm.id = 0;
    cameraForm.name = "";
  }

  function editCamera( camera: MaintenanceCamera ): void {
    cameraForm.id = camera.id;
    cameraForm.name = camera.name;
  }

  async function saveCamera(): Promise<void> {
    await runMutation( async () => {
      await requestJson( "/api/maintenance/cameras", {
        method: "POST",
        body: JSON.stringify( { ...cameraForm } ),
      } );
      resetCamera();
      await loadMaintenance();
      noticeMessage.value = "Camera saved.";
    } );
  }

  async function addClips(): Promise<void> {
    await runMutation( async () => {
      const result = await requestJson<ClipAddResult>( "/api/maintenance/clips", {
        method: "POST",
        body: JSON.stringify( {
          video_ids: clipForm.videoIds,
          match_id: clipForm.matchId,
          camera_id: clipForm.cameraId,
        } ),
      } );
      clipForm.videoIds = [];
      await loadMaintenance();
      emit( "clipsChanged" );
      noticeMessage.value = `Added ${ result.clips.length } clip(s); skipped ${ result.skipped } already registered.`;
    } );
  }

  async function moveClip( index: number, offset: -1 | 1 ): Promise<void> {
    const reordered = filteredClips.value.map( ( clip ) => clip.id );
    const target = index + offset;
    if ( !canReorder.value || target < 0 || target >= reordered.length ) return;
    [ reordered[ index ], reordered[ target ] ] = [ reordered[ target ], reordered[ index ] ];
    await runMutation( async () => {
      await requestJson( "/api/maintenance/clips/order", {
        method: "PUT",
        body: JSON.stringify( {
          match_id: clipMatchFilter.value,
          camera_id: clipCameraFilter.value,
          clip_ids: reordered,
        } ),
      } );
      await loadMaintenance();
      emit( "clipsChanged" );
      noticeMessage.value = "Clip order saved.";
    } );
  }

  function setSquadiFile( event: Event, field: "details" | "results" ): void {
    const input = event.currentTarget as HTMLInputElement;
    const file = input.files?.[ 0 ] ?? null;
    if ( field === "details" ) squadiDetailsFile.value = file;
    else squadiResultsFile.value = file;
  }

  async function importSquadi(): Promise<void> {
    if ( !squadiDetailsFile.value ) return;
    await runMutation( async () => {
      const form = new FormData();
      form.append( "matchDetails", squadiDetailsFile.value as File );
      if ( squadiResultsFile.value ) form.append( "results", squadiResultsFile.value );
      form.append( "division_index", String( divisionIndex.value ) );
      const result = await requestJson<SquadiImportResult>( "/api/maintenance/import-squadi", {
        method: "POST",
        body: form,
      } );
      squadiDetailsFile.value = null;
      squadiResultsFile.value = null;
      await loadMaintenance();
      noticeMessage.value = `Imported ${ result.matches_created } match(es), ${ result.persons_created } person(s).`;
    } );
  }

  async function createGenericPeople(): Promise<void> {
    await runMutation( async () => {
      const result = await requestJson<{ count: number }>( "/api/maintenance/generic-people", {
        method: "POST",
        body: "{}",
      } );
      await loadMaintenance();
      noticeMessage.value = `Created or verified ${ result.count } generic people.`;
    } );
  }

  onMounted( loadMaintenance );
</script>

<style scoped>
  .maintenance-panel {
    display: grid;
    gap: 1rem;
  }

  .panel-header,
  .section-header,
  .form-actions,
  .action-group {
    display: flex;
    align-items: center;
    gap: 0.6rem;
  }

  .panel-header,
  .section-header {
    justify-content: space-between;
  }

  .panel-header h2,
  .section-header h3 {
    margin: 0;
  }

  .panel-header p,
  .hint {
    margin: 0.3rem 0 0;
    color: #9aa9b8;
  }

  .maintenance-section {
    display: grid;
    gap: 0.7rem;
    padding: 1rem;
    border: 1px solid #2a3a48;
    border-radius: 0.5rem;
  }

  .maintenance-section h3 {
    margin: 0;
  }

  .form-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr));
    align-items: end;
    gap: 0.75rem;
  }

  label {
    display: grid;
    gap: 0.35rem;
  }

  input,
  select,
  button {
    font: inherit;
  }

  input,
  select {
    min-width: 0;
    padding: 0.45rem 0.55rem;
  }

  button {
    width: fit-content;
    padding: 0.45rem 0.7rem;
    cursor: pointer;
  }

  button:disabled {
    cursor: not-allowed;
  }

  .secondary {
    background: transparent;
  }

  .danger {
    color: #ff4d6d;
  }

  .table-wrap {
    overflow-x: auto;
  }

  table {
    width: 100%;
    border-collapse: collapse;
  }

  th,
  td {
    padding: 0.5rem;
    border-bottom: 1px solid #26333f;
    text-align: left;
    vertical-align: top;
  }

  .empty {
    color: #9aa9b8;
    text-align: center;
  }

  .message {
    margin: 0;
    padding: 0.65rem 0.8rem;
    background: rgba(57, 255, 136, 0.08);
    border-radius: 0.35rem;
  }

  .error {
    color: #ff4d6d;
    background: rgba(255, 77, 109, 0.1);
  }

  .hint {
    font-size: 0.9rem;
  }

  @media (max-width: 36rem) {

    .panel-header,
    .section-header {
      align-items: flex-start;
      flex-direction: column;
    }
  }
</style>
