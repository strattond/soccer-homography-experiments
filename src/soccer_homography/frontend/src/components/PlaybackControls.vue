<template>
  <div class="toolbar panel">
    <div class="frame-controls">
      <button class="secondary" :disabled=" !hasVideo " @click="$emit( 'seek', frame - 1 )">Previous frame</button>
      <label for="frame-input">Frame</label>
      <input id="frame-input" type="number" min="0" :max=" maxFrame " :value=" frame " :disabled=" !hasVideo "
        @change=" seekFromInput ">
      <input type="range" min="0" :max=" maxFrame " :value=" frame " :disabled=" !hasVideo " aria-label="Current frame"
        @input=" seekFromInput ">
      <button class="secondary" :disabled=" !hasVideo " @click="$emit( 'seek', frame + 1 )">Next frame</button>
    </div>
    <div class="range-controls">
      <label for="range-start">From</label>
      <input id="range-start" type="number" min="0" :max=" maxFrame " :value=" rangeStart " :disabled=" !hasVideo "
        @change="updateRange( 'start', $event )">
      <label for="range-end">To</label>
      <input id="range-end" type="number" min="0" :max=" maxFrame " :value=" rangeEnd " :disabled=" !hasVideo "
        @change="updateRange( 'end', $event )">
      <button :disabled=" !hasVideo " @click="$emit( 'detect-range' )">Detect range</button>
      <button class="secondary" :disabled=" !hasVideo " @click="$emit( 'detect-frame' )">Detect this frame</button>
      <button :disabled=" !hasVideo " @click="$emit( 'track-range' )">Track range</button>
      <button class="secondary" :disabled=" !hasVideo " @click="$emit( 'collect-crops' )">Collect crops</button>
      <button class="secondary" @click="$emit( 'heatmap' )">Build heatmaps</button>
      <button class="danger" :disabled=" !hasVideo " @click="$emit( 'delete-tracks' )">Delete tracks</button>
      <button class="secondary" :disabled=" !hasVideo || playing " @click="$emit( 'play' )">{{ playing ? "Playing..." :
        "Play homography" }}</button>
      <button class="danger" :disabled=" !playing " @click="$emit( 'stop' )">Stop playback</button>
      <button class="secondary" :disabled=" !hasVideo " @click="$emit( 'export', 'mp4' )">Export MP4</button>
      <button class="secondary" :disabled=" !hasVideo " @click="$emit( 'export', 'gif' )">Export GIF</button>
      <label class="inline-option"><input type="checkbox" :checked=" includeHeatmap "
          @change="$emit( 'update:includeHeatmap', checked( $event ) )"> Include heatmap</label>
      <label class="inline-option"><input type="checkbox" :checked=" fullClipRange "
          @change="$emit( 'update:fullClipRange', checked( $event ) )"> Full clip range</label>
    </div>
  </div>
</template>

<script setup lang="ts">
  defineProps<{
    frame: number;
    maxFrame: number;
    rangeStart: number;
    rangeEnd: number;
    hasVideo: boolean;
    playing: boolean;
    includeHeatmap: boolean;
    fullClipRange: boolean;
  }>();

  const emit = defineEmits<{
    seek: [ frame: number ];
    "update:rangeStart": [ frame: number ];
    "update:rangeEnd": [ frame: number ];
    "update:includeHeatmap": [ value: boolean ];
    "update:fullClipRange": [ value: boolean ];
    "detect-range": [];
    "detect-frame": [];
    "track-range": [];
    "collect-crops": [];
    heatmap: [];
    "delete-tracks": [];
    play: [];
    stop: [];
    export: [ format: "mp4" | "gif" ];
  }>();

  function seekFromInput( event: Event ): void {
    emit( "seek", Number( ( event.currentTarget as HTMLInputElement ).value ) );
  }

  function updateRange( which: "start" | "end", event: Event ): void {
    const frame = Number( ( event.currentTarget as HTMLInputElement ).value );
    if ( which === "start" ) emit( "update:rangeStart", frame );
    else emit( "update:rangeEnd", frame );
  }

  function checked( event: Event ): boolean {
    return ( event.currentTarget as HTMLInputElement ).checked;
  }
</script>
