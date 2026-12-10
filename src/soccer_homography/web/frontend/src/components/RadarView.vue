<template>
  <section class="panel">
    <div class="section-title">
      <h2>Bird's-eye tracking preview</h2>
      <slot name="controls"></slot>
    </div>
    <div class="preview-wrap">
      <canvas ref="canvas" width="440" height="292" aria-label="Bird's-eye tracking preview"></canvas>
      <img v-if=" heatmapSrc " :src=" heatmapSrc " alt="Selected role heatmap">
    </div>
    <p class="hint">Markers use participant role colors; the selected role heatmap is overlaid when available.</p>
  </section>
</template>

<script setup lang="ts">
  import { onMounted, ref, watch } from "vue";
  import type { AppSnapshot } from "../types";

  const props = defineProps<{ snapshot: AppSnapshot | null; selectedTrackId: number | null; heatmapSrc: string }>();
  const canvas = ref<HTMLCanvasElement | null>( null );
  let pitchImage: HTMLImageElement | null = null;

  watch( () => [ props.snapshot, props.selectedTrackId ] as const, draw, { deep: true } );
  onMounted( () => {
    pitchImage = new Image();
    pitchImage.src = "/api/pitch.png";
    pitchImage.addEventListener( "load", draw );
    draw();
  } );

  function draw(): void {
    const context = canvas.value?.getContext( "2d" );
    if ( !context ) return;
    const { width, height } = context.canvas;
    context.clearRect( 0, 0, width, height );
    if ( pitchImage?.complete && pitchImage.naturalWidth ) context.drawImage( pitchImage, 0, 0, width, height );
    const pitch = props.snapshot?.pitch;
    if ( !pitch ) return;
    for ( const track of props.snapshot?.tracks ?? [] ) {
      if ( !track.filtered_position ) continue;
      const pointX = track.filtered_position.x * pitch.scale_x + pitch.padding;
      const pointY = track.filtered_position.y * pitch.scale_y + pitch.padding;
      context.beginPath();
      context.fillStyle = roleColor( track.role );
      context.arc( pointX, pointY, track.id === props.selectedTrackId ? 8 : 5, 0, Math.PI * 2 );
      context.fill();
    }
  }

  function roleColor( role: string ): string {
    return {
      home_player: "#e63946",
      home_goalkeeper: "#ff9f1c",
      away_player: "#2979ff",
      away_goalkeeper: "#6c5ce7",
      referee: "#ffd60a",
    }[ role ] ?? "#222222";
  }
</script>
