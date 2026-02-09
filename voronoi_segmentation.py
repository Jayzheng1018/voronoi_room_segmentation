"""
Voronoi Segmentation for Room Segmentation

This module implements the Voronoi-based room segmentation algorithm.
Based on the C++ implementation from ipa_room_segmentation.

Algorithm Steps:
1. Create Generalized Voronoi Diagram
2. Prune Voronoi Graph (remove short branches)
3. Find Critical Points (local minima in distance to obstacles)
4. Draw Critical Lines (from critical points to nearest obstacles)
5. Filter Critical Lines (by angle - remove corners, keep doorways)
6. Region Growing (fill segmented areas)
7. Merge Rooms (combine small fragments)
"""

import numpy as np
import cv2
from typing import List, Tuple, Set, Dict, Optional
from dataclasses import dataclass, field
from collections import deque


@dataclass
class Room:
    """Class to represent a segmented room."""
    room_id: int
    members: List[Tuple[int, int]] = field(default_factory=list)
    neighbor_ids: Set[int] = field(default_factory=set)
    neighbor_statistics: Dict[int, int] = field(default_factory=dict)  # neighbor_id -> border_length
    area: float = 0.0
    perimeter: int = 0
    wall_perimeter: int = 0

    def insert_member_point(self, point: Tuple[int, int], map_resolution: float):
        """Add a point to this room."""
        self.members.append(point)
        self.area = len(self.members) * map_resolution * map_resolution

    def add_neighbor(self, neighbor_id: int):
        """Add neighbor statistics."""
        if neighbor_id in self.neighbor_statistics:
            self.neighbor_statistics[neighbor_id] += 1
        else:
            self.neighbor_statistics[neighbor_id] = 1
        self.perimeter += 1
        if neighbor_id == 0:
            self.wall_perimeter += 1

    def add_neighbor_id(self, neighbor_id: int):
        """Add a neighbor ID."""
        self.neighbor_ids.add(neighbor_id)

    def get_wall_to_perimeter_ratio(self) -> float:
        """Get ratio of wall contact to total perimeter."""
        if self.perimeter == 0:
            return 0.0
        return self.wall_perimeter / self.perimeter

    def get_neighbor_with_largest_common_border(self) -> int:
        """Get the neighbor ID with the largest shared border."""
        max_border = 0
        max_neighbor = 0
        for neighbor_id, border_len in self.neighbor_statistics.items():
            if neighbor_id != 0 and border_len > max_border:
                max_border = border_len
                max_neighbor = neighbor_id
        return max_neighbor

    def merge_room(self, other: 'Room', map_resolution: float):
        """Merge another room into this one."""
        self.members.extend(other.members)
        self.area = len(self.members) * map_resolution * map_resolution
        self.neighbor_ids.update(other.neighbor_ids)
        self.neighbor_ids.discard(self.room_id)
        self.neighbor_ids.discard(other.room_id)


class VoronoiSegmentation:
    """
    Voronoi-based room segmentation algorithm.

    Parameters:
    -----------
    room_area_factor_lower_limit : float
        Minimum room area in square meters
    room_area_factor_upper_limit : float
        Maximum room area in square meters
    neighborhood_index : int
        Parameter for critical point neighborhood search
    max_iterations : int
        Maximum iterations for neighborhood search
    min_critical_point_distance_factor : float
        Factor for filtering close critical points
    max_area_for_merging : float
        Maximum area for room merging
    """

    def __init__(self,
                 room_area_factor_lower_limit: float = 0.1,
                 room_area_factor_upper_limit: float = 1000.0,
                 neighborhood_index: int = 280,
                 max_iterations: int = 100,
                 min_critical_point_distance_factor: float = 1.6,
                 max_area_for_merging: float = 25.0,  # 增大合併閾值
                 min_angle_for_critical_line: float = 100.0):  # 新增：最小角度閾值

        self.room_area_factor_lower_limit = room_area_factor_lower_limit
        self.room_area_factor_upper_limit = room_area_factor_upper_limit
        self.neighborhood_index = neighborhood_index
        self.max_iterations = max_iterations
        self.min_critical_point_distance_factor = min_critical_point_distance_factor
        self.max_area_for_merging = max_area_for_merging
        self.min_angle_for_critical_line = min_angle_for_critical_line  # 角度太小的不畫（牆角）

    def segment_map(self, map_image: np.ndarray, map_resolution: float = 0.05,
                    display_map: bool = False) -> np.ndarray:
        """
        Segment a map into rooms using Voronoi diagram.

        Parameters:
        -----------
        map_image : np.ndarray
            Binary map image (255 = free space, 0 = obstacles)
        map_resolution : float
            Map resolution in meters per pixel
        display_map : bool
            Whether to display intermediate results

        Returns:
        --------
        np.ndarray
            Segmented map with different colors for each room
        """
        # Step I: Create Voronoi Graph
        voronoi_map = self._create_voronoi_graph(map_image.copy())

        if display_map:
            cv2.imshow("Voronoi Graph", voronoi_map)
            cv2.waitKey(1)

        # Step II: Prune Voronoi Graph and find node points
        voronoi_map, node_points = self._prune_voronoi_graph(voronoi_map)

        if display_map:
            cv2.imshow("Pruned Voronoi", voronoi_map)
            cv2.waitKey(1)

        # Step III: Find Critical Points
        distance_map = cv2.distanceTransform(map_image, cv2.DIST_L2, 5)
        distance_map = np.uint8(distance_map)

        # _find_critical_points 會修改 voronoi_map，將遍歷過的骨架點設為 255
        # 這樣後續 findContours 才能正確找到被 critical lines 分割的區域
        critical_points = self._find_critical_points(voronoi_map, distance_map)

        if display_map:
            display = map_image.copy()
            for pt in critical_points:
                cv2.circle(display, pt, 2, 128, -1)
            cv2.imshow("Critical Points", display)
            cv2.waitKey(1)

        # Step IV: Find basis points and draw critical lines
        segmented_map = map_image.astype(np.int32) * 256  # rescale: 255 -> 65280

        contours, _ = cv2.findContours(map_image.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

        critical_lines_map = voronoi_map.copy()
        self._draw_critical_lines(critical_lines_map, critical_points, contours, distance_map)

        if display_map:
            cv2.imshow("Critical Lines", critical_lines_map)
            cv2.waitKey(1)

        # Step V: Find and fill room contours
        rooms = self._find_and_fill_rooms(critical_lines_map, segmented_map, map_resolution)
        print(f"Found {len(rooms)} rooms.")

        # Step VI: Wavefront region growing
        self._wavefront_region_growing(segmented_map)

        if display_map:
            cv2.imshow("Before Merge", self._colorize_map(segmented_map))
            cv2.waitKey(1)

        # Step VII: Merge rooms
        self._merge_rooms(segmented_map, rooms, map_resolution)

        if display_map:
            cv2.imshow("After Merge", self._colorize_map(segmented_map))
            cv2.waitKey(0)

        return segmented_map

    def _create_voronoi_graph(self, map_image: np.ndarray) -> np.ndarray:
        """
        Create Generalized Voronoi Diagram using OpenCV Subdiv2D.

        Steps:
        1. Find contours of the map
        2. Add contour points to Delaunay triangulation
        3. Get Voronoi facets from triangulation
        4. Draw Voronoi edges inside the map
        """
        map_to_draw = map_image.copy()
        temp_map = map_image.copy()

        # Apply closing to remove noise
        temp_map = cv2.erode(temp_map, None)
        temp_map = cv2.dilate(temp_map, None)

        # Create Subdiv2D for Delaunay triangulation
        rect = (0, 0, map_to_draw.shape[1], map_to_draw.shape[0])
        subdiv = cv2.Subdiv2D(rect)

        # Find contours
        contours, hierarchy = cv2.findContours(temp_map, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

        # Fill contours
        cv2.drawContours(map_to_draw, contours, -1, 255, cv2.FILLED)

        # Add contour points to Subdiv2D
        for contour in contours:
            for point in contour:
                try:
                    subdiv.insert((float(point[0][0]), float(point[0][1])))
                except cv2.error:
                    pass  # Point outside bounds

        # Get Voronoi facets
        (facets, centers) = subdiv.getVoronoiFacetList([])

        # Erode map for checking valid Voronoi edges
        eroded_map = cv2.erode(temp_map, None, iterations=2)

        # Draw Voronoi edges
        self._draw_voronoi(map_to_draw, facets, 127, eroded_map)

        # Remove Voronoi lines in obstacle areas
        map_to_draw[map_image == 0] = 0

        return map_to_draw

    def _draw_voronoi(self, img: np.ndarray, facets: List, color: int, eroded_map: np.ndarray):
        """Draw Voronoi facets that are inside the valid map area."""
        for facet in facets:
            if len(facet) == 0:
                continue

            # Draw each edge of the facet
            for i in range(len(facet)):
                p1 = facet[i]
                p2 = facet[(i + 1) % len(facet)]

                # Check if both points are inside the valid area
                x1, y1 = int(p1[0]), int(p1[1])
                x2, y2 = int(p2[0]), int(p2[1])

                if (0 <= x1 < eroded_map.shape[1] and 0 <= y1 < eroded_map.shape[0] and
                    0 <= x2 < eroded_map.shape[1] and 0 <= y2 < eroded_map.shape[0] and
                    eroded_map[y1, x1] != 0 and eroded_map[y2, x2] != 0):
                    cv2.line(img, (x1, y1), (x2, y2), color, 1)

    def _prune_voronoi_graph(self, voronoi_map: np.ndarray) -> Tuple[np.ndarray, Set[Tuple[int, int]]]:
        """
        Prune the Voronoi graph by removing short branches.
        使用 scipy.ndimage 向量化加速。

        Steps:
        1. Find node points (points with >= 3 neighbors)
        2. Iteratively remove leaf nodes (points with only 1 neighbor)
        """
        from scipy import ndimage

        # 定義 8-connected kernel (不包含中心)
        kernel = np.array([[1, 1, 1],
                          [1, 0, 1],
                          [1, 1, 1]], dtype=np.uint8)

        # 建立二值化骨架圖
        skeleton = (voronoi_map == 127).astype(np.uint8)

        # Step 1: 向量化計算每個點的鄰居數量
        neighbor_count = ndimage.convolve(skeleton, kernel, mode='constant', cval=0)

        # 找出 node points (鄰居 >= 3)
        node_mask = (skeleton > 0) & (neighbor_count > 2)
        node_coords = np.where(node_mask)
        node_points: Set[Tuple[int, int]] = set(zip(node_coords[1], node_coords[0]))  # (u, v)

        print(f"    Found {len(node_points)} node points")

        # Step 2: 迭代修剪 leaf nodes
        for iteration in range(50):
            # 重新計算鄰居數量
            neighbor_count = ndimage.convolve(skeleton, kernel, mode='constant', cval=0)

            # 找出 leaf nodes (鄰居 <= 1) 且不是 node point
            leaf_mask = (skeleton > 0) & (neighbor_count <= 1) & (~node_mask)

            if not np.any(leaf_mask):
                break

            # 移除 leaf nodes
            skeleton[leaf_mask] = 0

        # 更新 voronoi_map: 只修改原本是 127 的骨架點
        # 被刪除的骨架點 (skeleton == 0 但原本 voronoi_map == 127) 變成 255
        removed_skeleton = (voronoi_map == 127) & (skeleton == 0)
        voronoi_map[removed_skeleton] = 255
        # 保留的骨架點維持 127

        print(f"    Pruning done in {iteration+1} iterations")

        return voronoi_map, node_points

    def _find_critical_points(self, voronoi_map: np.ndarray,
                              distance_map: np.ndarray) -> List[Tuple[int, int]]:
        """
        Find critical points on the Voronoi graph.

        Critical points are local minima in distance to obstacles
        along the Voronoi graph.
        """
        critical_points = []

        for v in range(voronoi_map.shape[0]):
            for u in range(voronoi_map.shape[1]):
                if voronoi_map[v, u] == 127:
                    # Dynamic neighborhood size based on distance to obstacle
                    dist_val = max(1, distance_map[v, u])
                    eps = self.neighborhood_index // dist_val

                    # Find neighborhood points along Voronoi graph
                    neighbor_points: Set[Tuple[int, int]] = {(u, v)}
                    temp_points = []
                    neighbor_count = 0
                    loop_counter = 0

                    while neighbor_count <= eps and loop_counter < self.max_iterations:
                        loop_counter += 1

                        for pt in list(neighbor_points):
                            for dv in range(-1, 2):
                                for du in range(-1, 2):
                                    if dv == 0 and du == 0:
                                        continue

                                    nv, nu = pt[1] + dv, pt[0] + du
                                    if (0 <= nv < voronoi_map.shape[0] and
                                        0 <= nu < voronoi_map.shape[1] and
                                        voronoi_map[nv, nu] == 127 and
                                        (nu, nv) not in neighbor_points):
                                        neighbor_count += 1
                                        temp_points.append((nu, nv))

                        # Add found points and mark as visited
                        for pt in temp_points:
                            neighbor_points.add(pt)
                            voronoi_map[pt[1], pt[0]] = 255
                        voronoi_map[v, u] = 255
                        temp_points.clear()

                    # Find local minimum in distance map
                    current_critical = (u, v)
                    for pt in neighbor_points:
                        if distance_map[pt[1], pt[0]] < distance_map[current_critical[1], current_critical[0]]:
                            current_critical = pt

                    critical_points.append(current_critical)

        return critical_points

    def _draw_critical_lines(self, voronoi_map: np.ndarray,
                             critical_points: List[Tuple[int, int]],
                             contours: List[np.ndarray],
                             distance_map: np.ndarray):
        """
        Draw critical lines from critical points to nearest obstacles.
        Filter lines by angle (keep large angles = doorways).
        """
        # Flatten all contour points from OpenCV contour format
        all_contour_points = []
        for contour in contours:
            for point in contour:
                # OpenCV contour format: each point is [[x, y]]
                all_contour_points.append((point[0, 0], point[0, 1]))

        if len(all_contour_points) < 2:
            return

        # Find basis points for each critical point
        basis_points_1 = []
        basis_points_2 = []
        angles = []
        lengths = []

        for cp in critical_points:
            # Find first nearest point
            min_dist_1 = float('inf')
            basis_1 = all_contour_points[0]
            vec_1 = (0, 0)

            for pt in all_contour_points:
                dx = pt[0] - cp[0]
                dy = pt[1] - cp[1]
                dist = np.sqrt(dx*dx + dy*dy)
                if dist < min_dist_1:
                    min_dist_1 = dist
                    basis_1 = pt
                    vec_1 = (dx, dy)

            # Find second nearest point (not too close to first)
            min_dist_2 = float('inf')
            basis_2 = all_contour_points[1] if len(all_contour_points) > 1 else all_contour_points[0]
            vec_2 = (0, 0)

            cp_dist = distance_map[cp[1], cp[0]]

            for pt in all_contour_points:
                dx = pt[0] - cp[0]
                dy = pt[1] - cp[1]
                dist = np.sqrt(dx*dx + dy*dy)

                # Distance from first basis point
                bx = basis_1[0] - pt[0]
                by = basis_1[1] - pt[1]
                basis_dist = np.sqrt(bx*bx + by*by)

                if dist > min_dist_1 and dist < min_dist_2 and basis_dist > cp_dist:
                    min_dist_2 = dist
                    basis_2 = pt
                    vec_2 = (dx, dy)

            # Calculate angle between vectors
            if min_dist_1 > 0 and min_dist_2 > 0:
                dot = vec_1[0] * vec_2[0] + vec_1[1] * vec_2[1]
                cos_angle = dot / (min_dist_1 * min_dist_2)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.degrees(np.arccos(cos_angle))
            else:
                angle = 0

            basis_points_1.append(basis_1)
            basis_points_2.append(basis_2)
            angles.append(angle)
            lengths.append(min_dist_1 + min_dist_2)

        # Filter and draw critical lines
        for i, cp in enumerate(critical_points):
            draw = True

            # 步驟 5: 過濾角度太小的線（牆角）
            if angles[i] < self.min_angle_for_critical_line:
                draw = False
                continue

            for j, cp2 in enumerate(critical_points):
                if i == j:
                    continue

                # Distance between critical points
                dx = cp2[0] - cp[0]
                dy = cp2[1] - cp[1]
                cp_dist = np.sqrt(dx*dx + dy*dy)

                # Check if too close
                threshold = distance_map[cp[1], cp[0]] * self.min_critical_point_distance_factor
                if cp_dist < threshold:
                    # Keep the one with larger angle
                    if angles[i] < angles[j]:
                        draw = False
                    elif angles[i] == angles[j]:
                        if lengths[i] > lengths[j] and (lengths[j] > 3 or i > j):
                            draw = False

            if draw:
                cv2.line(voronoi_map, cp, basis_points_1[i], 0, 2)
                cv2.line(voronoi_map, cp, basis_points_2[i], 0, 2)

    def _find_and_fill_rooms(self, critical_lines_map: np.ndarray,
                             segmented_map: np.ndarray,
                             map_resolution: float) -> List[Room]:
        """Find room contours and fill with random colors."""
        rooms = []
        used_colors = set()

        contours, hierarchy = cv2.findContours(critical_lines_map, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

        if hierarchy is None:
            return rooms

        for i, contour in enumerate(contours):
            # Only process non-hole contours
            if hierarchy[0][i][3] == -1:
                area = map_resolution * map_resolution * cv2.contourArea(contour)

                if self.room_area_factor_lower_limit <= area <= self.room_area_factor_upper_limit:
                    # Generate unique random color
                    for _ in range(1000):
                        color = np.random.randint(13056, 65280)
                        if color not in used_colors:
                            break

                    used_colors.add(color)
                    cv2.drawContours(segmented_map, [contour], 0, color, 1)

                    room = Room(room_id=color)
                    for pt in contour:
                        room.insert_member_point((pt[0][0], pt[0][1]), map_resolution)
                    rooms.append(room)

        return rooms

    def _wavefront_region_growing(self, segmented_map: np.ndarray):
        """
        Spread colored regions to neighboring white pixels.
        使用 scipy.ndimage 向量化加速。
        """
        from scipy import ndimage

        # 定義 3x3 kernel
        kernel = np.ones((3, 3), dtype=np.int32)

        max_iterations = 500
        for iteration in range(max_iterations):
            # 找出未分配的白色像素 (> 65279)
            unassigned = segmented_map > 65279
            if not np.any(unassigned):
                break

            # 對於每個有顏色的區域，向外擴展一層
            # 使用 maximum filter 來擴展（但只擴展到未分配區域）

            # 方法：找每個未分配像素的有效鄰居
            changed = False

            # 向量化：用 generic_filter 或簡單的 shift 操作
            # 檢查 8 個方向
            shifts = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

            for dy, dx in shifts:
                # Shift the map
                shifted = np.roll(np.roll(segmented_map, dy, axis=0), dx, axis=1)

                # 找出可以填充的位置：未分配 且 shifted 有有效值
                valid_fill = unassigned & (shifted > 0) & (shifted <= 65279)

                if np.any(valid_fill):
                    segmented_map[valid_fill] = shifted[valid_fill]
                    changed = True

            if not changed:
                break

        print(f"    Region growing done in {iteration+1} iterations")

    def _merge_rooms(self, segmented_map: np.ndarray, rooms: List[Room], map_resolution: float):
        """
        Merge small room fragments according to various criteria from the paper.

        論文規則:
        a) 合併死胡同：小於閾值、只有一個鄰居且接觸牆壁 < 75%
        b) 合併微小雜訊：小區域與共享邊界 >= 20% 的鄰居合併
        c) 合併房間內部碎片：只有1個鄰居 + 該鄰居最多2個鄰居 + 牆壁比例 >= 50%
        d) 合併共享邊界：小房間共享 >= 20%，大房間共享 >= 10%
        e) 合併家具破碎區：與鄰居接觸 > 40% 周長
        """
        # Update room members and neighbors
        self._update_room_statistics(segmented_map, rooms, map_resolution)

        # Sort rooms ascending by area
        rooms.sort(key=lambda r: r.area)

        # 建立 room_id -> room 的映射，用於檢查鄰居的鄰居數
        def get_room_by_id(room_id):
            for r in rooms:
                if r.room_id == room_id:
                    return r
            return None

        # a) 合併死胡同：小於閾值、只有1個鄰居、接觸牆壁 < 75%
        print("Merge step a) dead-ends (1 neighbor, wall < 75%)...")
        self._merge_by_criteria(segmented_map, rooms, map_resolution,
            lambda r: (len([n for n in r.neighbor_ids if n != 0]) == 1 and
                      r.area < self.max_area_for_merging and
                      r.get_wall_to_perimeter_ratio() < 0.75))

        # b) 合併微小雜訊：面積 < A_noise，共享邊界 >= 20%
        print("Merge step b) small noise (area < 2m², border >= 20%)...")
        self._merge_by_criteria(segmented_map, rooms, map_resolution,
            lambda r: (r.area < 2.0 and r.perimeter > 0 and
                      r.neighbor_statistics.get(r.get_neighbor_with_largest_common_border(), 0) / r.perimeter >= 0.2))

        # c) 合併房間內部碎片：
        #    (i) 只有1個鄰居，且該鄰居最多有2個鄰居
        #    (ii) 至少 50% 周長接觸牆壁
        print("Merge step c) room interior parts (1 neighbor with <=2 neighbors, wall >= 50%)...")
        def criteria_c(r):
            if r.get_wall_to_perimeter_ratio() < 0.5:
                return False
            non_wall_neighbors = [n for n in r.neighbor_ids if n != 0]
            if len(non_wall_neighbors) != 1:
                return False
            # 檢查該鄰居最多有2個鄰居
            neighbor = get_room_by_id(non_wall_neighbors[0])
            if neighbor is None:
                return False
            neighbor_count = len([n for n in neighbor.neighbor_ids if n != 0])
            return neighbor_count <= 2

        self._merge_by_criteria(segmented_map, rooms, map_resolution, criteria_c)

        # d) 合併共享邊界：較小房間共享 >= 20%，較大房間共享 >= 10%
        print("Merge step d) shared border (small >= 20%, large >= 10%)...")
        def criteria_d(r):
            if r.perimeter == 0:
                return False
            max_neighbor_id = r.get_neighbor_with_largest_common_border()
            if max_neighbor_id == 0:
                return False

            # 小房間的共享邊界比例
            small_ratio = r.neighbor_statistics.get(max_neighbor_id, 0) / r.perimeter
            if small_ratio < 0.2:
                return False

            # 檢查大房間的共享邊界比例
            neighbor = get_room_by_id(max_neighbor_id)
            if neighbor is None or neighbor.perimeter == 0:
                return False

            large_ratio = neighbor.neighbor_statistics.get(r.room_id, 0) / neighbor.perimeter
            return large_ratio >= 0.1

        self._merge_by_criteria(segmented_map, rooms, map_resolution, criteria_d)

        # e) 合併家具破碎區：與鄰居接觸 > 40% 周長
        print("Merge step e) furniture fragments (border > 40%)...")
        self._merge_by_criteria(segmented_map, rooms, map_resolution,
            lambda r: (r.perimeter > 0 and
                      r.neighbor_statistics.get(r.get_neighbor_with_largest_common_border(), 0) / r.perimeter > 0.4))

        # 額外步驟：再次清理剩餘的小區域
        print("Merge step f) final cleanup of small areas...")
        self._merge_by_criteria(segmented_map, rooms, map_resolution,
            lambda r: r.area < self.max_area_for_merging * 0.5)

        print(f"Final room count: {len(rooms)}")

    def _update_room_statistics(self, segmented_map: np.ndarray, rooms: List[Room], map_resolution: float):
        """Update room members and neighbor statistics. 向量化加速版本。"""
        from scipy import ndimage

        # Clear existing data
        for room in rooms:
            room.members.clear()
            room.neighbor_ids.clear()
            room.neighbor_statistics.clear()
            room.perimeter = 0
            room.wall_perimeter = 0
            room.area = 0

        # Create ID to room mapping
        id_to_room = {room.room_id: room for room in rooms}

        # 向量化計算每個房間的面積
        unique_ids, counts = np.unique(segmented_map, return_counts=True)
        for uid, count in zip(unique_ids, counts):
            if uid in id_to_room:
                id_to_room[uid].area = count * map_resolution * map_resolution

        # 向量化計算邊界像素
        # 使用 erosion 找出邊界
        for room in rooms:
            room_id = room.room_id
            mask = (segmented_map == room_id)

            # 找出該房間的邊界像素（與其他區域相鄰的像素）
            eroded = ndimage.binary_erosion(mask)
            boundary = mask & ~eroded

            # 統計邊界上的鄰居
            boundary_coords = np.where(boundary)
            for y, x in zip(boundary_coords[0], boundary_coords[1]):
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < segmented_map.shape[0] and 0 <= nx < segmented_map.shape[1]:
                            neighbor_id = segmented_map[ny, nx]
                            if neighbor_id != room_id:
                                room.add_neighbor(neighbor_id)
                                if neighbor_id != 0:
                                    room.add_neighbor_id(neighbor_id)

    def _merge_by_criteria(self, segmented_map: np.ndarray, rooms: List[Room],
                           map_resolution: float, criteria_func):
        """Generic room merging based on criteria function."""
        i = 0
        while i < len(rooms):
            room = rooms[i]

            if criteria_func(room):
                merge_id = room.get_neighbor_with_largest_common_border()
                merge_idx = None

                for j, r in enumerate(rooms):
                    if r.room_id == merge_id:
                        merge_idx = j
                        break

                if merge_idx is not None:
                    # Merge rooms
                    target = rooms[merge_idx]
                    target.merge_room(room, map_resolution)

                    # Update segmented map
                    segmented_map[segmented_map == room.room_id] = target.room_id

                    # Remove merged room
                    rooms.pop(i)

                    # Update statistics and restart
                    self._update_room_statistics(segmented_map, rooms, map_resolution)
                    rooms.sort(key=lambda r: r.area)
                    i = 0
                    continue

            i += 1

    def _colorize_map(self, segmented_map: np.ndarray) -> np.ndarray:
        """Convert segmented map to colored image for visualization."""
        colored = np.zeros((*segmented_map.shape, 3), dtype=np.uint8)

        unique_ids = np.unique(segmented_map)
        for uid in unique_ids:
            if uid == 0:
                continue
            mask = segmented_map == uid
            color = np.random.randint(50, 255, 3)
            colored[mask] = color

        return colored


def main():
    """Test the Voronoi segmentation."""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python voronoi_segmentation.py <map_image>")
        print("Creating test map...")

        # Create a simple test map
        test_map = np.zeros((300, 400), dtype=np.uint8)
        test_map[20:280, 20:380] = 255  # Main area

        # Add some walls to create rooms
        test_map[20:200, 150:160] = 0  # Vertical wall
        test_map[100:110, 20:150] = 0  # Horizontal wall
        test_map[100:110, 160:300] = 0  # Horizontal wall

        # Add doorways
        test_map[140:160, 150:160] = 255  # Door in vertical wall
        test_map[100:110, 60:80] = 255  # Door in horizontal wall
        test_map[100:110, 200:220] = 255  # Door in horizontal wall

        map_image = test_map
    else:
        map_image = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
        if map_image is None:
            print(f"Error: Could not load image {sys.argv[1]}")
            return

        # Threshold to binary
        _, map_image = cv2.threshold(map_image, 250, 255, cv2.THRESH_BINARY)

    # Create segmentation object
    segmenter = VoronoiSegmentation(
        room_area_factor_lower_limit=0.1,
        room_area_factor_upper_limit=1000.0,
        neighborhood_index=280,
        max_iterations=100,
        min_critical_point_distance_factor=1.6,
        max_area_for_merging=25.0,  # 增大合併閾值
        min_angle_for_critical_line=100.0  # 過濾牆角（角度<100度）
    )

    # Segment the map
    segmented = segmenter.segment_map(map_image, map_resolution=0.05, display_map=True)

    # Show result
    colored = segmenter._colorize_map(segmented)
    cv2.imshow("Final Segmentation", colored)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
