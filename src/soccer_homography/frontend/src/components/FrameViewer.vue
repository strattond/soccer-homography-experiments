<template>
  <div ref="container" class="frame-viewer">
    <canvas ref="canvas" class="frame-viewer-canvas" :aria-label=" `Video frame ${ frame }` " @pointerdown=" onPointerDown "
      @pointermove=" onPointerMove " @pointerup=" onPointerUp " @pointercancel=" onPointerUp " @contextmenu=" onContextMenu "
      @wheel.prevent=" onWheel " />
    <div v-if=" loadError " class="frame-viewer-error" role="alert">{{ loadError }}</div>
    <div class="frame-viewer-controls">
      <button type="button" aria-label="Zoom out" @click="changeZoom( 0.8 )">−</button>
      <button type="button" aria-label="Fit frame" @click=" fitFrame ">Fit</button>
      <button type="button" aria-label="Zoom in" @click="changeZoom( 1.25 )">+</button>
    </div>
  </div>
</template>

<script setup lang="ts">
  import { onBeforeUnmount, onMounted, ref, watch } from "vue";
  import { jpegFrameProvider } from "../frameProvider";
  import type { FrameProvider, ProvidedFrame } from "../frameProvider";
  import type { AppSnapshot, Point2D } from "../types";

  type HoughLine = readonly [ number, number, number, number ];

  const props = withDefaults( defineProps<{
    snapshot: AppSnapshot;
    frame: number;
    selectedTrackId?: number | null;
    houghLines?: HoughLine[];
    pendingImagePoint?: Point2D | null;
    calibrationMode?: boolean;
    provider?: FrameProvider;
  }>(), {
    houghLines: () => [],
    selectedTrackId: null,
    pendingImagePoint: null,
    calibrationMode: false,
    provider: () => jpegFrameProvider,
  } );

  const emit = defineEmits<{
    ( event: "frame-loaded", frame: ProvidedFrame ): void;
    ( event: "frame-load-error", message: string ): void;
    ( event: "image-point-selected", point: Point2D ): void;
    ( event: "calibration-point-moved", payload: { index: number; point: Point2D } ): void;
    ( event: "calibration-point-delete", index: number ): void;
  }>();

  const container = ref<HTMLDivElement | null>( null );
  const canvas = ref<HTMLCanvasElement | null>( null );
  const loadedFrame = ref<ProvidedFrame | null>( null );
  const loadError = ref( "" );

  let abortController: AbortController | null = null;
  let resizeObserver: ResizeObserver | null = null;
  let zoom = 1;
  let panX = 0;
  let panY = 0;
  let fitScale = 1;
  let pointerStart: Point2D | null = null;
  let panStart: Point2D | null = null;
  let markerDrag: { index: number; point: Point2D; moved: boolean } | null = null;
  // Optimistic position kept until the server snapshot echoes the moved coordinate,
  // so a dropped marker never snaps back to its stale position before the PATCH lands.
  let pendingMarkerDrags: Map<number, Point2D> = new Map();
  let addPointAt: Point2D | null = null;

  function reconcilePendingMarkerDrag( index: number, coords: Point2D ): void {
    const pending = pendingMarkerDrags.get( index );
    if ( pending && Math.hypot( coords.x - pending.x, coords.y - pending.y ) < 0.5 / ( ( fitScale * zoom ) || 1 ) ) {
      pendingMarkerDrags.delete( index );
    }
  }

  watch(
    () => [ props.frame, props.provider ] as const,
    () => void loadFrame(),
    { immediate: true },
  );
  watch(
    () => [ props.snapshot, props.selectedTrackId, props.houghLines, props.pendingImagePoint, props.calibrationMode ] as const,
    draw,
    { deep: true },
  );

  onMounted( () => {
    if ( container.value ) {
      resizeObserver = new ResizeObserver( draw );
      resizeObserver.observe( container.value );
    }
    draw();
  } );

  onBeforeUnmount( () => {
    abortController?.abort();
    resizeObserver?.disconnect();
    closeFrame( loadedFrame.value );
  } );

  async function loadFrame(): Promise<void> {
    abortController?.abort();
    const controller = new AbortController();
    abortController = controller;
    loadError.value = "";

    try {
      const result = await props.provider.getFrame( props.frame, controller.signal );
      if ( controller.signal.aborted ) {
        closeFrame( result );
        return;
      }
      closeFrame( loadedFrame.value );
      loadedFrame.value = result;
      emit( "frame-loaded", result );
      draw();
    } catch ( error ) {
      if ( controller.signal.aborted ) return;
      loadError.value = error instanceof Error ? error.message : String( error );
      emit( "frame-load-error", loadError.value );
    }
  }

  function closeFrame( result: ProvidedFrame | null ): void {
    const image = result?.image;
    if ( image && "close" in image && typeof image.close === "function" ) {
      image.close();
    }
  }

  function draw(): void {
    const target = canvas.value;
    const bounds = container.value?.getBoundingClientRect();
    const current = loadedFrame.value;
    if ( !target || !bounds ) return;

    const ratio = window.devicePixelRatio || 1;
    const width = Math.max( 1, Math.round( bounds.width * ratio ) );
    const height = Math.max( 1, Math.round( bounds.height * ratio ) );
    if ( target.width !== width || target.height !== height ) {
      target.width = width;
      target.height = height;
    }
    const context = target.getContext( "2d" );
    if ( !context ) return;

    context.setTransform( ratio, 0, 0, ratio, 0, 0 );
    context.clearRect( 0, 0, bounds.width, bounds.height );
    context.fillStyle = "#111";
    context.fillRect( 0, 0, bounds.width, bounds.height );
    if ( !current ) return;

    fitScale = Math.min( bounds.width / current.width, bounds.height / current.height );
    const scale = fitScale * zoom;
    const offsetX = ( bounds.width - current.width * scale ) / 2 + panX;
    const offsetY = ( bounds.height - current.height * scale ) / 2 + panY;
    context.save();
    context.translate( offsetX, offsetY );
    context.scale( scale, scale );
    context.drawImage( current.image, 0, 0, current.width, current.height );

    const state = current.state;
    if ( props.snapshot.options.image.showHough ) {
      context.strokeStyle = "#00eaff";
      context.lineWidth = 2 / scale;
      for ( const [ x1, y1, x2, y2 ] of props.houghLines ) {
        drawLine( context, x1, y1, x2, y2 );
      }
    }

    // Field projection lines depend on the current calibration points. After a marker
    // drag PATCH the server returns updated `projected_field_lines`, so we redraw them
    // here alongside everything else driven by the snapshot — no extra trigger needed.
    const lines = props.snapshot.projected_field_lines;
    if ( props.snapshot.options.image.showProjectedField && Array.isArray( lines ) ) {
      context.strokeStyle = "rgba(40, 255, 125, .8)";
      context.lineWidth = 2 / scale;
      for ( const segment of lines ) {
        drawLine( context, segment[ 0 ][ 0 ], segment[ 0 ][ 1 ], segment[ 1 ][ 0 ], segment[ 1 ][ 1 ] );
      }
    }

    context.strokeStyle = "#35a6ff";
    context.lineWidth = 2 / scale;
    for ( const box of state.boxes ) {
      context.strokeRect( box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1 );
    }

    for ( const track of state.tracks ) {
      const box = track.boxes;
      if ( !box ) continue;
      const selected = track.id === props.selectedTrackId;
      context.strokeStyle = selected ? "#ffdf42" : "#ff7043";
      context.lineWidth = ( selected ? 4 : 2 ) / scale;
      context.strokeRect( box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1 );
      context.fillStyle = "#101820";
      context.fillRect( box.x1, Math.max( 0, box.y1 - 20 / scale ), 70 / scale, 19 / scale );
      context.fillStyle = "#fff";
      context.font = `${ 14 / scale }px "Segoe UI", sans-serif`;
      context.fillText( `#${ track.id }`, box.x1 + 5 / scale, Math.max( 14 / scale, box.y1 - 5 / scale ) );
    }

    const points = props.snapshot.homography.image_points;
    points.forEach( ( selection, index ) => {
      reconcilePendingMarkerDrag( index, selection.coords );
      const point = markerDrag?.index === index ? markerDrag.point : ( pendingMarkerDrags.get( index ) ?? selection.coords );
      const radius = 7 / scale;
      // Green = server-confirmed; pink = optimistic, still waiting for the PATCH to echo.
      const confirmed = !pendingMarkerDrags.has( index );
      context.beginPath();
      context.arc( point.x, point.y, radius, 0, Math.PI * 2 );
      context.fillStyle = confirmed ? "#52e28a" : "#ff6fb1";
      context.fill();
      context.strokeStyle = "#101820";
      context.lineWidth = 2 / scale;
      context.stroke();
      context.fillStyle = "#101820";
      context.font = `bold ${ 14 / scale }px "Segoe UI", sans-serif`;
      context.fillText( String( index + 1 ), point.x + 8 / scale, point.y - 8 / scale );
    } );

    if ( props.pendingImagePoint ) {
      context.beginPath();
      context.fillStyle = "#ffe34a";
      context.arc( props.pendingImagePoint.x, props.pendingImagePoint.y, 7 / scale, 0, Math.PI * 2 );
      context.fill();
    }
    context.restore();
  }

  function drawLine(
    context: CanvasRenderingContext2D,
    x1: number,
    y1: number,
    x2: number,
    y2: number,
  ): void {
    context.beginPath();
    context.moveTo( x1, y1 );
    context.lineTo( x2, y2 );
    context.stroke();
  }

  function canvasPoint( event: { clientX: number; clientY: number } ): Point2D {
    const bounds = canvas.value!.getBoundingClientRect();
    const current = loadedFrame.value!;
    const scale = fitScale * zoom;
    return {
      x: ( event.clientX - bounds.left - ( bounds.width - current.width * scale ) / 2 - panX ) / scale,
      y: ( event.clientY - bounds.top - ( bounds.height - current.height * scale ) / 2 - panY ) / scale,
    };
  }

  function findMarker( point: Point2D ): number | null {
    const threshold = 10 / Math.max( fitScale * zoom, 0.0001 );
    let nearest: number | null = null;
    let nearestDistance = threshold;
    props.snapshot.homography.image_points.forEach( ( marker, index ) => {
      const drawn = pendingMarkerDrags.get( index ) ?? marker.coords;
      const distance = Math.hypot( drawn.x - point.x, drawn.y - point.y );
      if ( distance <= nearestDistance ) {
        nearest = index;
        nearestDistance = distance;
      }
    } );
    return nearest;
  }

  function onPointerDown( event: PointerEvent ): void {
    if ( !loadedFrame.value ) return;
    canvas.value?.setPointerCapture( event.pointerId );
    pointerStart = { x: event.clientX, y: event.clientY };
    const point = canvasPoint( event );
    const markerIndex = event.button === 0 ? findMarker( point ) : null;

    if ( markerIndex !== null ) {
      markerDrag = { index: markerIndex, point, moved: false };
      addPointAt = null;
      panStart = null;
    } else if ( event.button !== 0 || event.shiftKey || !props.calibrationMode ) {
      panStart = { x: panX, y: panY };
      addPointAt = null;
    } else {
      addPointAt = point;
      panStart = null;
    }
  }

  function onPointerMove( event: PointerEvent ): void {
    if ( !pointerStart || !loadedFrame.value ) return;
    if ( markerDrag ) {
      const point = canvasPoint( event );
      markerDrag = { ...markerDrag, point, moved: true };
      draw();
    } else if ( panStart ) {
      panX = panStart.x + event.clientX - pointerStart.x;
      panY = panStart.y + event.clientY - pointerStart.y;
      draw();
    } else if ( addPointAt && Math.hypot( event.clientX - pointerStart.x, event.clientY - pointerStart.y ) > 4 ) {
      addPointAt = null;
    }
  }

  function onPointerUp(): void {
    if ( markerDrag?.moved ) {
      pendingMarkerDrags.set( markerDrag.index, markerDrag.point );
      emit( "calibration-point-moved", { index: markerDrag.index, point: markerDrag.point } );
    } else if (
      addPointAt
      && props.calibrationMode
      && addPointAt.x >= 0
      && addPointAt.y >= 0
      && addPointAt.x <= loadedFrame.value!.width
      && addPointAt.y <= loadedFrame.value!.height
    ) {
      emit( "image-point-selected", addPointAt );
    }
    pointerStart = null;
    panStart = null;
    markerDrag = null;
    addPointAt = null;
    draw();
  }

  function onContextMenu( event: MouseEvent ): void {
    if ( !loadedFrame.value ) return;
    const point = canvasPoint( event );
    const markerIndex = findMarker( point );
    if ( markerIndex === null ) return;
    event.preventDefault();
    emit( "calibration-point-delete", markerIndex );
  }

  function onWheel( event: WheelEvent ): void {
    if ( !loadedFrame.value ) return;
    const before = canvasPoint( event );
    const factor = event.deltaY < 0 ? 1.1 : 1 / 1.1;
    zoom = Math.min( 12, Math.max( 0.2, zoom * factor ) );
    const bounds = canvas.value!.getBoundingClientRect();
    const newScale = fitScale * zoom;
    panX = event.clientX - bounds.left - ( bounds.width - loadedFrame.value.width * newScale ) / 2 - before.x * newScale;
    panY = event.clientY - bounds.top - ( bounds.height - loadedFrame.value.height * newScale ) / 2 - before.y * newScale;
    draw();
  }

  function changeZoom( factor: number ): void {
    const center: Point2D = loadedFrame.value
      ? { x: loadedFrame.value.width / 2, y: loadedFrame.value.height / 2 }
      : { x: 0, y: 0 };
    zoom = Math.min( 12, Math.max( 0.2, zoom * factor ) );
    if ( loadedFrame.value && container.value ) {
      const bounds = container.value.getBoundingClientRect();
      const newScale = fitScale * zoom;
      panX = ( bounds.width / 2 ) - ( bounds.width - loadedFrame.value.width * newScale ) / 2 - center.x * newScale;
      panY = ( bounds.height / 2 ) - ( bounds.height - loadedFrame.value.height * newScale ) / 2 - center.y * newScale;
    }
    draw();
  }

  function fitFrame(): void {
    zoom = 1;
    panX = 0;
    panY = 0;
    draw();
  }
</script>

<style scoped>
  .frame-viewer {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    min-height: 16rem;
    overflow: hidden;
    background: #111;
  }

  .frame-viewer-canvas {
    position: absolute;
    inset: 0;
    display: block;
    width: 100%;
    height: 100%;
    touch-action: none;
    cursor: crosshair;
  }

  .frame-viewer-controls {
    position: absolute;
    top: 0.5rem;
    right: 0.5rem;
    display: flex;
    gap: 0.25rem;
  }

  .frame-viewer-controls button {
    min-width: 2rem;
  }

  .frame-viewer-error {
    position: absolute;
    inset: auto 0 0;
    padding: 0.5rem;
    color: var(--danger, #ff4d6d);
    border-top: 1px solid rgba(255, 77, 109, .35);
    background: rgba(33, 10, 18, .85);
  }
</style>
