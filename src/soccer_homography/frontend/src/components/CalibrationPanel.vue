<template>
  <section class="panel">
    <div class="section-title">
      <h2>Pitch map</h2>
      <div class="button-row">
        <button class="secondary" :disabled=" !snapshot " @click="$emit( 'compute', fitAll )">Recompute</button>
        <button :disabled=" !snapshot?.clip_id " @click="$emit( 'save' )">Save calibration</button>
        <button class="secondary" :disabled=" !snapshot?.clip_id " @click="$emit( 'export' )">Export JSON</button>
        <label class="file-button secondary">Import JSON<input type="file" accept="application/json"
            @change=" importFile "></label>
      </div>
    </div>
    <PitchView :snapshot=" snapshot " :pending-image-point=" pendingImagePoint "
      @world-point-selected="$emit( 'world-point-selected', $event )"
      @point-moved=" ( index, point ) => $emit( 'point-moved', index, point ) "
      @point-removed="$emit( 'point-removed', $event )" />
    <div class="mapping-status">
      <span>{{ status }}</span>
      <label><input type="checkbox" :checked=" fitAll "
          @change="$emit( 'update:fitAll', ( $event.currentTarget as HTMLInputElement ).checked )"> Fit all calibration
        points</label>
    </div>
    <div class="calibration-list">
      <span v-for=" ( point, index ) in snapshot?.homography.image_points ?? [] " :key=" index " class="calibration-entry">
        {{ index + 1 }}: ({{ Math.round( point.coords.x ) }}, {{ Math.round( point.coords.y ) }}) ↔
        ({{ snapshot?.homography.world_points[ index ]?.coords.x.toFixed( 1 ) }}, {{
          snapshot?.homography.world_points[ index ]?.coords.y.toFixed( 1 ) }})
      </span>
    </div>
  </section>
</template>

<script setup lang="ts">
  import { computed } from "vue";
  import PitchView from "./PitchView.vue";
  import type { AppSnapshot, Point2D } from "../types";

  const props = defineProps<{
    snapshot: AppSnapshot | null;
    pendingImagePoint: Point2D | null;
    fitAll: boolean;
  }>();

  const emit = defineEmits<{
    "update:fitAll": [ value: boolean ];
    "world-point-selected": [ point: Point2D ];
    "point-moved": [ index: number, point: Point2D ];
    "point-removed": [ index: number ];
    compute: [ fitAll: boolean ];
    save: [];
    export: [];
    import: [ file: File ];
  }>();

  const status = computed( () => {
    if ( props.snapshot?.homography.valid ) return "Homography computed";
    const count = props.snapshot?.homography.image_points.length ?? 0;
    return `${ count } paired calibration point(s); at least 4 required`;
  } );

  function importFile( event: Event ): void {
    const input = event.currentTarget as HTMLInputElement;
    const file = input.files?.[ 0 ];
    if ( file ) emit( "import", file );
    input.value = "";
  }
</script>
