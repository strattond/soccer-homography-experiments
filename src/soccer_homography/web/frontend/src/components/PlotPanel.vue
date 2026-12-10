<template>
  <details class="panel">
    <summary>
      <h2>Track plots</h2>
    </summary>
    <canvas ref="canvas" width="800" height="440" aria-label="Track position and velocity plots"></canvas>
  </details>
</template>

<script setup lang="ts">
  import { onMounted, ref, watch } from "vue";
  import type { PlotFrame } from "../types";

  const props = defineProps<{
    frames: PlotFrame[];
    rangeStart: number;
    rangeEnd: number;
    selectedTrackId: number | null;
  }>();

  const canvas = ref<HTMLCanvasElement | null>( null );
  watch( () => [ props.frames, props.rangeStart, props.rangeEnd, props.selectedTrackId ] as const, draw, { deep: true } );
  onMounted( draw );

  function draw(): void {
    const context = canvas.value?.getContext( "2d" );
    if ( !context ) return;
    const { width, height } = context.canvas;
    context.clearRect( 0, 0, width, height );
    if ( props.selectedTrackId === null ) {
      context.fillStyle = "#9aa9b8";
      context.fillText( "Select a track with homography data to view plots", 12, 24 );
      return;
    }
    if ( props.rangeStart > props.rangeEnd ) {
      context.fillStyle = "#ff4d6d";
      context.fillText( "Start frame must not exceed finish frame", 12, 24 );
      return;
    }
    const values = props.frames.filter( ( item ) => item.frame >= props.rangeStart && item.frame <= props.rangeEnd );
    drawSeriesChart( context, values, {
      x: ( item ) => item.filtered_position?.x ?? item.raw_position?.x ?? null,
      y: ( item ) => item.filtered_position?.y ?? item.raw_position?.y ?? null,
      title: "Position (m)",
      top: 0,
      height: height / 2,
    } );
    drawSeriesChart( context, values, {
      x: ( item ) => item.filtered_velocity?.x ?? null,
      y: ( item ) => item.filtered_velocity?.y ?? null,
      title: "Velocity (m/s)",
      top: height / 2,
      height: height / 2,
    } );
  }

  function drawSeriesChart(
    context: CanvasRenderingContext2D,
    frames: PlotFrame[],
    series: { x: ( frame: PlotFrame ) => number | null; y: ( frame: PlotFrame ) => number | null; title: string; top: number; height: number },
  ): void {
    const left = 54;
    const right = context.canvas.width - 12;
    const top = series.top + 24;
    const bottom = series.top + series.height - 20;
    context.fillStyle = "#9aa9b8";
    context.font = "bold 12px Segoe UI";
    context.fillText( series.title, 8, series.top + 15 );
    if ( right <= left || bottom <= top ) return;
    const samples = frames.flatMap( ( item ) => [ series.x( item ), series.y( item ) ] ).filter( ( value ): value is number => value !== null && Number.isFinite( value ) );
    if ( !samples.length ) {
      context.fillStyle = "#9aa9b8";
      context.font = "11px Segoe UI";
      context.fillText( "No homography data in this frame range", left, ( top + bottom ) / 2 );
      return;
    }
    let minimum = Math.min( ...samples );
    let maximum = Math.max( ...samples );
    if ( minimum === maximum ) { minimum -= 0.5; maximum += 0.5; }
    const padding = ( maximum - minimum ) * 0.08;
    minimum -= padding;
    maximum += padding;
    const firstFrame = frames[ 0 ]?.frame ?? 0;
    const lastFrame = frames.at( -1 )?.frame ?? firstFrame + 1;
    const x = ( frame: number ) => left + ( frame - firstFrame ) / Math.max( 1, lastFrame - firstFrame ) * ( right - left );
    const y = ( value: number ) => bottom - ( value - minimum ) / ( maximum - minimum ) * ( bottom - top );
    context.strokeStyle = "rgba(255, 255, 255, 0.12)";
    for ( let tick = 0; tick <= 4; tick += 1 ) {
      const lineY = top + ( bottom - top ) * tick / 4;
      context.beginPath();
      context.moveTo( left, lineY );
      context.lineTo( right, lineY );
      context.stroke();
    }
    for ( const [ getValue, color ] of [ [ series.x, "#ff9f1c" ], [ series.y, "#39ff88" ] ] as const ) {
      context.strokeStyle = color;
      context.beginPath();
      let active = false;
      for ( const frame of frames ) {
        const value = getValue( frame );
        if ( value === null || !Number.isFinite( value ) ) { active = false; continue; }
        if ( active ) context.lineTo( x( frame.frame ), y( value ) );
        else context.moveTo( x( frame.frame ), y( value ) );
        active = true;
      }
      context.stroke();
    }
    context.fillStyle = "#9aa9b8";
    context.font = "10px Segoe UI";
    context.fillText( String( firstFrame ), left, bottom + 12 );
    context.textAlign = "right";
    context.fillText( String( lastFrame ), right, bottom + 12 );
    context.textAlign = "start";
  }
</script>
