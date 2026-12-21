<template>
  <canvas ref="canvas" width="440" height="292" aria-label="Soccer pitch calibration canvas" @click=" selectPoint "
    @pointerdown=" startDrag " @pointerup=" finishDrag " @pointercancel="dragIndex = null"
    @contextmenu=" removePoint "></canvas>
</template>

<script setup lang="ts">
  import { onMounted, ref, watch } from "vue";
  import type { AppSnapshot, Point2D } from "../types";

  const props = defineProps<{
    snapshot: AppSnapshot | null;
    pendingImagePoint: Point2D | null;
  }>();

  const emit = defineEmits<{
    "world-point-selected": [ point: Point2D ];
    "point-moved": [ index: number, point: Point2D ];
    "point-removed": [ index: number ];
  }>();

  const canvas = ref<HTMLCanvasElement | null>( null );
  const dragIndex = ref<number | null>( null );
  let pitchImage: HTMLImageElement | null = null;
  let suppressClick = false;

  watch( () => [ props.snapshot, props.pendingImagePoint ] as const, draw, { deep: true } );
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

    pitch.vertices.forEach( ( [ x, y ], index ) => {
      drawPoint( context, worldToCanvas( { x, y } ), pitch.labels[ index ] ?? index + 1, "#ffe34a" );
    } );
    props.snapshot?.homography.world_points.forEach( ( point, index ) => {
      drawPoint( context, worldToCanvas( point.coords ), index + 1, "#52e28a" );
    } );
  }

  function drawPoint( context: CanvasRenderingContext2D, point: Point2D, label: number, color: string ): void {
    context.beginPath();
    context.fillStyle = color;
    context.strokeStyle = "#102030";
    context.lineWidth = 1;
    context.arc( point.x, point.y, 6, 0, Math.PI * 2 );
    context.fill();
    context.stroke();
    context.fillStyle = "#102030";
    context.font = "12px Segoe UI";
    context.fillText( String( label ), point.x + 7, point.y - 6 );
  }

  function worldToCanvas( point: Point2D ): Point2D {
    const pitch = props.snapshot!.pitch;
    return {
      x: point.x * pitch.scale_x + pitch.padding,
      y: point.y * pitch.scale_y + pitch.padding,
    };
  }

  function canvasPosition( event: MouseEvent | PointerEvent ): Point2D {
    const element = canvas.value!;
    const rect = element.getBoundingClientRect();
    return {
      x: ( event.clientX - rect.left ) * element.width / rect.width,
      y: ( event.clientY - rect.top ) * element.height / rect.height,
    };
  }

  function canvasToWorld( point: Point2D ): Point2D | null {
    const pitch = props.snapshot?.pitch;
    if ( !pitch ) return null;
    const min = pitch.padding;
    const maxX = min + pitch.length * pitch.scale_x;
    const maxY = min + pitch.width * pitch.scale_y;
    if ( point.x < min || point.x > maxX || point.y < min || point.y > maxY ) return null;
    return {
      x: ( point.x - pitch.padding ) / pitch.scale_x,
      y: ( point.y - pitch.padding ) / pitch.scale_y,
    };
  }

  function nearestWorldPoint( position: Point2D ): number | null {
    const points = props.snapshot?.homography.world_points ?? [];
    let nearest: { index: number; distance: number } | null = null;
    for ( const [ index, item ] of points.entries() ) {
      const projected = worldToCanvas( item.coords );
      const distance = ( projected.x - position.x ) ** 2 + ( projected.y - position.y ) ** 2;
      if ( distance < 12 ** 2 && ( !nearest || distance < nearest.distance ) ) nearest = { index, distance };
    }
    return nearest?.index ?? null;
  }

  function snapToPitch( position: Point2D ): Point2D | null {
    const pitch = props.snapshot?.pitch;
    if ( !pitch ) return null;
    const thresholdSquared = 12 ** 2;
    let nearestVertex: Point2D | null = null;
    let nearestVertexDistance = thresholdSquared;
    for ( const [ worldX, worldY ] of pitch.vertices ) {
      const projected = worldToCanvas( { x: worldX, y: worldY } );
      const distance = ( position.x - projected.x ) ** 2 + ( position.y - projected.y ) ** 2;
      if ( distance <= nearestVertexDistance ) {
        nearestVertexDistance = distance;
        nearestVertex = { x: worldX, y: worldY };
      }
    }
    if ( nearestVertex ) return nearestVertex;

    let nearestLinePoint: Point2D | null = null;
    let nearestLineDistance = Number.POSITIVE_INFINITY;
    for ( const [ start, end ] of pitch.edges ) {
      const first = worldToCanvas( { x: pitch.vertices[ start - 1 ][ 0 ], y: pitch.vertices[ start - 1 ][ 1 ] } );
      const second = worldToCanvas( { x: pitch.vertices[ end - 1 ][ 0 ], y: pitch.vertices[ end - 1 ][ 1 ] } );
      const dx = second.x - first.x;
      const dy = second.y - first.y;
      const lengthSquared = dx * dx + dy * dy;
      const ratio = lengthSquared === 0
        ? 0
        : Math.max( 0, Math.min( 1, ( ( position.x - first.x ) * dx + ( position.y - first.y ) * dy ) / lengthSquared ) );
      const point = { x: first.x + ratio * dx, y: first.y + ratio * dy };
      const distance = ( position.x - point.x ) ** 2 + ( position.y - point.y ) ** 2;
      if ( distance < nearestLineDistance ) {
        nearestLineDistance = distance;
        nearestLinePoint = point;
      }
    }
    if ( nearestLinePoint && nearestLineDistance <= thresholdSquared ) return canvasToWorld( nearestLinePoint );
    return canvasToWorld( position );
  }

  function selectPoint( event: MouseEvent ): void {
    if ( suppressClick ) {
      suppressClick = false;
      return;
    }
    if ( !props.pendingImagePoint ) return;
    const point = snapToPitch( canvasPosition( event ) );
    if ( point ) emit( "world-point-selected", point );
  }

  function startDrag( event: PointerEvent ): void {
    if ( event.button !== 0 ) return;
    const index = nearestWorldPoint( canvasPosition( event ) );
    if ( index === null ) return;
    dragIndex.value = index;
    canvas.value?.setPointerCapture( event.pointerId );
    event.preventDefault();
  }

  function finishDrag( event: PointerEvent ): void {
    if ( dragIndex.value === null ) return;
    const index = dragIndex.value;
    dragIndex.value = null;
    suppressClick = true;
    const point = canvasToWorld( canvasPosition( event ) );
    if ( point ) emit( "point-moved", index, point );
  }

  function removePoint( event: MouseEvent ): void {
    const index = nearestWorldPoint( canvasPosition( event ) );
    if ( index === null ) return;
    event.preventDefault();
    emit( "point-removed", index );
  }
</script>
