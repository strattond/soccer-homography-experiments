<template>
  <div class="segment-minimap-wrap">
    <canvas ref="canvas" width="800" height="48" aria-label="Track segment timeline; click to seek"
      @click=" seek "></canvas>
    <div class="segment-minimap-toolbar">
      <span>{{ label }}</span>
      <div class="segment-minimap-actions">
        <button class="secondary" :disabled=" !track?.segments.length " @click="$emit( 'navigate-segment', -1 )">Previous
          segment</button>
        <button class="secondary" :disabled=" !track?.segments.length " @click="$emit( 'navigate-segment', 1 )">Next
          segment</button>
        <button class="secondary" :disabled=" !track " @click="$emit( 'split-segment' )">Split after current frame</button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
  import { computed, onMounted, ref, watch } from "vue";
  import type { TrackSnapshot } from "../types";

  const props = defineProps<{
    totalFrames: number;
    currentFrame: number;
    processedRanges: [ number, number ][];
    track: TrackSnapshot | null;
  }>();

  const emit = defineEmits<{
    seek: [ frame: number ];
    "navigate-segment": [ direction: -1 | 1 ];
    "split-segment": [];
  }>();

  const canvas = ref<HTMLCanvasElement | null>( null );
  const label = computed( () => {
    if ( props.totalFrames <= 0 ) return "Load a clip to view processed frames and segments";
    if ( !props.track ) return "Select a track · green processed frames · yellow current frame";
    return `Track ${ props.track.id } · ${ props.track.segments.length } segment(s) · red unassigned / blue assigned · yellow current`;
  } );

  watch(
    () => [ props.totalFrames, props.currentFrame, props.processedRanges, props.track ] as const,
    draw,
    { deep: true },
  );
  onMounted( draw );

  function draw(): void {
    const context = canvas.value?.getContext( "2d" );
    if ( !context ) return;
    const { width, height } = context.canvas;
    context.clearRect( 0, 0, width, height );
    context.fillStyle = "#404040";
    context.fillRect( 0, 0, width, height );
    if ( props.totalFrames <= 0 ) return;
    const frameWidth = width / props.totalFrames;
    for ( const [ start, end ] of props.processedRanges ) {
      context.fillStyle = "#38845a";
      context.fillRect( start * frameWidth, 0, Math.max( frameWidth, ( end - start + 1 ) * frameWidth ), height );
    }
    for ( const segment of props.track?.segments ?? [] ) {
      context.fillStyle = segment.person_id === null ? "#e44848" : "#357ee8";
      context.fillRect( segment.frame_start * frameWidth, 6, Math.max( 2, ( segment.frame_end - segment.frame_start + 1 ) * frameWidth ), height - 12 );
    }
    const frameX = props.currentFrame / Math.max( 1, props.totalFrames - 1 ) * width;
    context.fillStyle = "#ffe34a";
    context.fillRect( Math.min( width - 2, frameX ), 0, 2, height );
  }

  function seek( event: MouseEvent ): void {
    const element = canvas.value;
    if ( !element || props.totalFrames <= 0 ) return;
    const rect = element.getBoundingClientRect();
    const position = ( event.clientX - rect.left ) / rect.width;
    emit( "seek", Math.round( position * ( props.totalFrames - 1 ) ) );
  }
</script>
