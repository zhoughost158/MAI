import numpy as np
from osgeo import gdal, ogr, osr
import matplotlib.pyplot as plt
from tqdm import trange
import os
import math
import shutil
import tempfile
import csv

# Add GDAL exception handling
gdal.UseExceptions()


class MAIBufferCalculator:
    def __init__(self):
        self.driver_shp = ogr.GetDriverByName('ESRI Shapefile')
        self.driver_mem = ogr.GetDriverByName('Memory')
        self.pixel_size = 30  # Pixel size (meters)
        self.pixel_area = self.pixel_size * self.pixel_size  # Pixel area
        self.processed_points = set()  # Record processed point IDs
        # Define target coordinate system: CGCS2000 3 Degree GK CM 108E (EPSG:4526)
        self.target_srs = osr.SpatialReference()
        self.target_srs.ImportFromEPSG(4526)
        # Store paths of reprojected raster files
        self.reprojected_rasters = {}

    def reproject_raster(self, input_raster, output_raster, target_srs=None):
        """Reproject raster data to target coordinate system"""
        try:
            if target_srs is None:
                target_srs = self.target_srs

            print(f"Reprojecting raster: {os.path.basename(input_raster)} -> {os.path.basename(output_raster)}")

            # Execute reprojection
            warp_options = gdal.WarpOptions(
                dstSRS=target_srs,
                resampleAlg=gdal.GRA_NearestNeighbour,
                creationOptions=['COMPRESS=LZW']
            )

            gdal.Warp(output_raster, input_raster, options=warp_options)

            # Verify reprojection result
            dataset = gdal.Open(output_raster)
            if dataset is not None:
                proj = dataset.GetProjection()
                geotrans = dataset.GetGeoTransform()
                print(f"Reprojection completed, new coordinate system: {proj}")
                print(f"New geotransform parameters: {geotrans}")
                dataset = None
                return True
            else:
                print("Reprojection failed")
                return False

        except Exception as e:
            print(f"Reprojection error: {e}")
            return False

    def check_and_reproject(self, raster_file, temp_dir, year_period, file_type):
        """Check and reproject raster to target coordinate system"""
        try:
            # Create unique identifier
            file_key = f"{year_period}_{file_type}"

            # If already reprojected, return path directly
            if file_key in self.reprojected_rasters:
                return self.reprojected_rasters[file_key]

            # Read original raster's spatial reference
            dataset = gdal.Open(raster_file)
            if dataset is None:
                raise FileNotFoundError(f"Cannot open file: {raster_file}")

            original_proj = dataset.GetProjection()
            original_srs = osr.SpatialReference()
            original_srs.ImportFromWkt(original_proj)
            dataset = None

            # Check if already in target coordinate system
            if original_srs.IsSame(self.target_srs):
                print(f"Raster {os.path.basename(raster_file)} already uses target coordinate system, no need to reproject")
                self.reprojected_rasters[file_key] = raster_file
                return raster_file

            # Create path for reprojected file
            base_name = os.path.splitext(os.path.basename(raster_file))[0]
            reprojected_file = os.path.join(temp_dir, f"{base_name}_reprojected.tif")

            # Execute reprojection
            if self.reproject_raster(raster_file, reprojected_file):
                self.reprojected_rasters[file_key] = reprojected_file
                return reprojected_file
            else:
                print(f"Reprojection failed, using original file: {raster_file}")
                self.reprojected_rasters[file_key] = raster_file
                return raster_file

        except Exception as e:
            print(f"Error checking reprojection: {e}")
            self.reprojected_rasters[file_key] = raster_file
            return raster_file

    def read_img_data(self, filename):
        """Read raster data"""
        dataset = gdal.Open(filename)
        if dataset is None:
            raise FileNotFoundError(f"Cannot open file: {filename}")

        im_width = dataset.RasterXSize
        im_height = dataset.RasterYSize
        im_data = dataset.ReadAsArray(0, 0, im_width, im_height)
        im_proj = dataset.GetProjection()
        im_geotrans = dataset.GetGeoTransform()

        # Add debug information
        print(f"Reading raster file: {filename}")
        print(f"Data shape: {im_data.shape}")
        print(f"Data type: {im_data.dtype}")
        print(f"Data range: {np.min(im_data)} to {np.max(im_data)}")

        # Check NoData value
        band = dataset.GetRasterBand(1)
        no_data = band.GetNoDataValue()
        if no_data is not None:
            print(f"NoData value: {no_data}")

        # Count unique values
        unique_values, counts = np.unique(im_data, return_counts=True)
        print(f"Raster data unique value distribution: {dict(zip(unique_values, counts))}")

        del dataset
        return im_data, im_proj, im_geotrans, im_width, im_height

    def write_img(self, filename, im_proj, im_geotrans, im_data):
        """Write GeoTIFF file using target coordinate system"""
        if 'int8' in im_data.dtype.name:
            datatype = gdal.GDT_Byte
        elif 'int16' in im_data.dtype.name:
            datatype = gdal.GDT_UInt16
        else:
            datatype = gdal.GDT_Float32

        if len(im_data.shape) == 3:
            im_bands, im_height, im_width = im_data.shape
        else:
            im_bands, (im_height, im_width) = 1, im_data.shape

        driver = gdal.GetDriverByName("GTiff")
        dataset = driver.Create(filename, im_width, im_height, im_bands, datatype)

        # Use target coordinate system
        dataset.SetGeoTransform(im_geotrans)
        dataset.SetProjection(self.target_srs.ExportToWkt())

        if im_bands == 1:
            dataset.GetRasterBand(1).WriteArray(im_data)
            dataset.GetRasterBand(1).SetNoDataValue(-9999)
        else:
            for i in range(im_bands):
                dataset.GetRasterBand(i + 1).WriteArray(im_data[i])
                dataset.GetRasterBand(i + 1).SetNoDataValue(-9999)
        del dataset

    def create_output_structure(self, base_output_dir, year_period):
        """Create output directory structure"""
        year_dir = os.path.join(base_output_dir, year_period)
        buffers_dir = os.path.join(year_dir, "Buffers")
        points_dir = os.path.join(year_dir, "Points")
        tables_dir = os.path.join(year_dir, "Tables")
        mai_dir = os.path.join(year_dir, "MAI")
        reprojected_dir = os.path.join(year_dir, "Reprojected")  # New reprojected data directory

        for dir_path in [year_dir, buffers_dir, points_dir, tables_dir, mai_dir, reprojected_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)

        return buffers_dir, points_dir, tables_dir, mai_dir, reprojected_dir

    def raster_to_point(self, raster_file, output_shp, value=1):
        """Convert raster cells with specific value to point vector, using target coordinate system"""
        try:
            # Read raster data
            data, proj, geotrans, width, height = self.read_img_data(raster_file)

            # Create output vector file
            if os.path.exists(output_shp):
                self.driver_shp.DeleteDataSource(output_shp)

            ds = self.driver_shp.CreateDataSource(output_shp)

            # Use target coordinate system
            layer = ds.CreateLayer('points', self.target_srs, ogr.wkbPoint)

            # Use short field names to avoid warnings
            layer.CreateField(ogr.FieldDefn('ID', ogr.OFTInteger))
            layer.CreateField(ogr.FieldDefn('Value', ogr.OFTInteger))
            layer.CreateField(ogr.FieldDefn('Row', ogr.OFTInteger))
            layer.CreateField(ogr.FieldDefn('Col', ogr.OFTInteger))

            # Convert raster coordinates to geographic coordinates
            def pixel2coord(x, y):
                x_geo = geotrans[0] + x * geotrans[1] + y * geotrans[2]
                y_geo = geotrans[3] + x * geotrans[4] + y * geotrans[5]
                return x_geo, y_geo

            # Find all cells with value 1 and create points
            feature_id = 0
            valid_points = 0

            for y in range(height):
                for x in range(width):
                    if data[y, x] == value:
                        try:
                            x_geo, y_geo = pixel2coord(x, y)
                            point = ogr.Geometry(ogr.wkbPoint)
                            point.AddPoint(x_geo, y_geo)

                            feature = ogr.Feature(layer.GetLayerDefn())
                            feature.SetGeometry(point)
                            feature.SetField('ID', int(feature_id))
                            feature.SetField('Value', int(data[y, x]))
                            feature.SetField('Row', int(y))
                            feature.SetField('Col', int(x))
                            layer.CreateFeature(feature)

                            feature_id += 1
                            valid_points += 1
                            feature = None
                        except Exception as e:
                            print(f"Error creating point feature (position {x}, {y}): {e}")
                            continue

            ds = None
            print(f"Successfully created {valid_points} point features")
            return valid_points

        except Exception as e:
            print(f"raster_to_point error: {e}")
            raise

    def create_buffer(self, input_shp, output_shp, buffer_distance, buffer_level):
        """Create buffers for point vectors, only process unprocessed points"""
        try:
            # Read input file
            if not os.path.exists(input_shp):
                raise FileNotFoundError(f"Input file does not exist: {input_shp}")

            ds = ogr.Open(input_shp)
            if ds is None:
                raise RuntimeError(f"Cannot open file: {input_shp}")

            layer = ds.GetLayer()
            srs = layer.GetSpatialRef()

            # Create output file
            if os.path.exists(output_shp):
                self.driver_shp.DeleteDataSource(output_shp)

            out_ds = self.driver_shp.CreateDataSource(output_shp)

            # Use target coordinate system
            out_layer = out_ds.CreateLayer('buffer', self.target_srs, ogr.wkbPolygon)

            # Copy fields
            feature_defn = layer.GetLayerDefn()
            for i in range(feature_defn.GetFieldCount()):
                field_defn = feature_defn.GetFieldDefn(i)
                out_layer.CreateField(field_defn)

            # Add buffer fields (using short field names)
            out_layer.CreateField(ogr.FieldDefn('BufDist', ogr.OFTReal))
            out_layer.CreateField(ogr.FieldDefn('BufLevel', ogr.OFTInteger))
            out_layer.CreateField(ogr.FieldDefn('CircleArea', ogr.OFTReal))  # Add circle area field

            # Create buffers for each unprocessed point
            buffer_count = 0
            for feature in layer:
                try:
                    point_id = feature.GetField('ID') or 0

                    # Only process unprocessed points
                    if point_id in self.processed_points:
                        continue

                    geometry = feature.GetGeometryRef()
                    if geometry is not None:
                        buffer_geom = geometry.Buffer(buffer_distance)

                        out_feature = ogr.Feature(out_layer.GetLayerDefn())
                        out_feature.SetGeometry(buffer_geom)

                        # Copy attributes
                        for i in range(feature_defn.GetFieldCount()):
                            field_name = feature_defn.GetFieldDefn(i).GetNameRef()
                            field_value = feature.GetField(i)
                            if field_value is not None:
                                out_feature.SetField(field_name, field_value)

                        # Calculate buffer circle area
                        circle_area = math.pi * buffer_distance * buffer_distance

                        # Set buffer attributes
                        out_feature.SetField('BufDist', float(buffer_distance))
                        out_feature.SetField('BufLevel', int(buffer_level))
                        out_feature.SetField('CircleArea', float(circle_area))

                        out_layer.CreateFeature(out_feature)
                        out_feature = None
                        buffer_count += 1
                except Exception as e:
                    print(f"Error creating buffer: {e}")
                    continue

            ds = None
            out_ds = None
            print(f"Successfully created {buffer_count} buffers")
            return buffer_count

        except Exception as e:
            print(f"create_buffer error: {e}")
            raise

    def calculate_buffer_area(self, buffer_shp):
        """Calculate buffer area and add to attribute table"""
        try:
            ds = ogr.Open(buffer_shp, 1)  # 1 indicates writable
            if ds is None:
                raise RuntimeError(f"Cannot open file: {buffer_shp}")

            layer = ds.GetLayer()

            # Check if Area field already exists
            area_field_index = layer.FindFieldIndex('Area', 1)
            if area_field_index == -1:
                # Add area field
                area_field = ogr.FieldDefn('Area', ogr.OFTReal)
                area_field.SetWidth(20)
                area_field.SetPrecision(6)
                layer.CreateField(area_field)

            # Calculate area for each buffer
            for feature in layer:
                try:
                    geometry = feature.GetGeometryRef()
                    if geometry is not None:
                        area = geometry.GetArea()
                        feature.SetField('Area', float(area))
                        layer.SetFeature(feature)
                except Exception as e:
                    print(f"Error calculating area: {e}")
                    continue

            ds = None
            print("Buffer area calculation completed")

        except Exception as e:
            print(f"calculate_buffer_area error: {e}")
            raise

    def check_spatial_reference(self, buffer_shp, raster_file):
        """Check if spatial reference systems are consistent"""
        try:
            # Read raster's spatial reference
            raster_ds = gdal.Open(raster_file)
            raster_proj = raster_ds.GetProjection()
            raster_srs = osr.SpatialReference()
            raster_srs.ImportFromWkt(raster_proj)

            # Get raster geotransform parameters
            raster_geotrans = raster_ds.GetGeoTransform()
            print(f"Raster geotransform parameters: {raster_geotrans}")
            raster_ds = None

            # Read buffer's spatial reference
            buffer_ds = ogr.Open(buffer_shp)
            buffer_layer = buffer_ds.GetLayer()
            buffer_srs = buffer_layer.GetSpatialRef()
            buffer_ds = None

            # Compare spatial references
            if buffer_srs and raster_srs.IsSame(buffer_srs):
                print("Spatial reference systems are consistent")
                return True
            else:
                print("Spatial reference systems are inconsistent!")
                if buffer_srs:
                    print(f"Buffer SRS: {buffer_srs.ExportToPrettyWkt()}")
                print(f"Raster SRS: {raster_srs.ExportToPrettyWkt()}")
                return False

        except Exception as e:
            print(f"Error checking spatial reference: {e}")
            return False

    def safe_set_field(self, feature, field_name, value, field_type):
        """Safely set field value to avoid type errors"""
        try:
            if value is None:
                if field_type == ogr.OFTInteger:
                    value = 0
                elif field_type == ogr.OFTReal:
                    value = 0.0
                else:
                    value = ""

            if field_type == ogr.OFTInteger:
                feature.SetField(field_name, int(value))
            elif field_type == ogr.OFTReal:
                feature.SetField(field_name, float(value))
            else:
                feature.SetField(field_name, str(value))

        except Exception as e:
            print(f"Error setting field {field_name}: {e}, value: {value}, type: {type(value)}")
            # Set default value
            if field_type == ogr.OFTInteger:
                feature.SetField(field_name, 0)
            elif field_type == ogr.OFTReal:
                feature.SetField(field_name, 0.0)

    def zonal_statistics_precise(self, buffer_shp, raster_file, buffer_level):
        """Precise buffer internal detection - fix geometry containment judgment issues"""
        try:
            print(f"Starting precise buffer internal detection, buffer level: {buffer_level}")

            # Read raster data
            raster_data, raster_proj, raster_geotrans, width, height = self.read_img_data(raster_file)

            # Read buffer data
            buffer_ds = ogr.Open(buffer_shp)
            buffer_layer = buffer_ds.GetLayer()

            # Create memory result table
            mem_driver = ogr.GetDriverByName('Memory')
            mem_ds = mem_driver.CreateDataSource('memory')
            mem_layer = mem_ds.CreateLayer('zonal_stats', geom_type=ogr.wkbNone)

            # Create fields
            mem_layer.CreateField(ogr.FieldDefn('PointID', ogr.OFTInteger))
            mem_layer.CreateField(ogr.FieldDefn('ForestCnt', ogr.OFTInteger))
            mem_layer.CreateField(ogr.FieldDefn('TotalCnt', ogr.OFTInteger))
            mem_layer.CreateField(ogr.FieldDefn('CircleArea', ogr.OFTReal))
            mem_layer.CreateField(ogr.FieldDefn('ForestArea', ogr.OFTReal))

            # Geographic coordinate to pixel coordinate function - more precise version
            def geo2pixel(x_geo, y_geo):
                # Use more precise conversion formula
                x = (x_geo - raster_geotrans[0]) / raster_geotrans[1]
                y = (y_geo - raster_geotrans[3]) / raster_geotrans[5]
                return int(round(x)), int(round(y))

            stats_count = 0
            total_forest_pixels = 0

            print(f"Starting to process {buffer_layer.GetFeatureCount()} buffers...")

            for buffer_feature in buffer_layer:
                try:
                    buffer_geom = buffer_feature.GetGeometryRef()
                    if buffer_geom is None:
                        continue

                    # Get attributes
                    point_id = buffer_feature.GetField('ID') or 0
                    circle_area = buffer_feature.GetField('CircleArea') or 0.0
                    buffer_distance = buffer_feature.GetField('BufDist') or 0.0

                    # Get buffer center point
                    center_point = buffer_geom.Centroid()
                    center_x = center_point.GetX()
                    center_y = center_point.GetY()

                    # Convert center point to raster coordinates
                    center_col, center_row = geo2pixel(center_x, center_y)

                    # Calculate number of pixels corresponding to buffer radius
                    buffer_radius_pixels = buffer_distance / self.pixel_size

                    # Calculate search range (in pixels)
                    search_radius = int(math.ceil(buffer_radius_pixels))

                    # Determine search window
                    min_row = max(0, center_row - search_radius)
                    max_row = min(height - 1, center_row + search_radius)
                    min_col = max(0, center_col - search_radius)
                    max_col = min(width - 1, center_col + search_radius)

                    forest_count = 0
                    total_count = 0

                    # Only traverse within reasonable search range
                    for row in range(min_row, max_row + 1):
                        for col in range(min_col, max_col + 1):
                            # Calculate distance from current pixel to center point (in pixels)
                            distance_pixels = math.sqrt((col - center_col) ** 2 + (row - center_row) ** 2)

                            # If distance <= buffer radius (in pixels), it's inside the buffer
                            if distance_pixels <= buffer_radius_pixels:
                                total_count += 1
                                if raster_data[row, col] == 1:
                                    forest_count += 1

                    # Calculate forest area
                    forest_area = forest_count * self.pixel_area
                    total_forest_pixels += forest_count

                    # Create result feature
                    feature = ogr.Feature(mem_layer.GetLayerDefn())
                    feature.SetField('PointID', point_id)
                    feature.SetField('ForestCnt', forest_count)
                    feature.SetField('TotalCnt', total_count)
                    feature.SetField('CircleArea', circle_area)
                    feature.SetField('ForestArea', forest_area)
                    mem_layer.CreateFeature(feature)
                    feature = None

                    stats_count += 1

                    # Debug information: show detailed information for first few buffers
                    if stats_count <= 5:
                        print(
                            f"Debug - Buffer {point_id}: Center({center_col},{center_row}), Search radius{search_radius}pixels, "
                            f"Forest pixels{forest_count}, Total pixels{total_count}")

                    if stats_count % 100 == 0:
                        print(f"Processed {stats_count} buffers, current buffer forest pixels: {forest_count}")

                except Exception as e:
                    print(f"Error processing buffer {stats_count}: {e}")
                    continue

            buffer_ds = None
            print(f"Precise detection completed: {stats_count} buffers, total forest pixels: {total_forest_pixels}")
            return mem_ds, mem_layer

        except Exception as e:
            print(f"zonal_statistics_precise error: {e}")
            raise

    def save_zonal_table_as_csv(self, mem_layer, output_csv):
        """Save zonal statistics table in memory as CSV file"""
        try:
            # Create CSV file
            with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)

                # Write header
                headers = []
                feature_defn = mem_layer.GetLayerDefn()
                for i in range(feature_defn.GetFieldCount()):
                    field_name = feature_defn.GetFieldDefn(i).GetNameRef()
                    headers.append(field_name)

                writer.writerow(headers)

                # Write data
                mem_layer.ResetReading()
                for feature in mem_layer:
                    row = []
                    for i in range(feature_defn.GetFieldCount()):
                        field_name = feature_defn.GetFieldDefn(i).GetNameRef()
                        field_value = feature.GetField(field_name)
                        if field_value is None:
                            field_value = ""
                        row.append(field_value)
                    writer.writerow(row)

            print(f"Zonal statistics table saved as CSV: {output_csv}")

        except Exception as e:
            print(f"save_zonal_table_as_csv error: {e}")
            raise

    def calculate_mai_values(self, buffer_shp, zonal_mem_layer, output_buffer_with_mai, buffer_level):
        """Calculate MAI values and add to buffer attribute table, only output buffers with forest pixels"""
        try:
            # Read buffers
            buffer_ds = ogr.Open(buffer_shp)
            buffer_layer = buffer_ds.GetLayer()
            srs = buffer_layer.GetSpatialRef()

            # Create MAI dictionary
            mai_dict = {}
            zonal_mem_layer.ResetReading()

            valid_mai_count = 0
            for feature in zonal_mem_layer:
                point_id = feature.GetField('PointID') or 0
                forest_count = feature.GetField('ForestCnt') or 0
                total_count = feature.GetField('TotalCnt') or 0
                circle_area = feature.GetField('CircleArea') or 0.0
                forest_area = feature.GetField('ForestArea') or 0.0

                # Corrected MAI calculation formula: buffer_level - (forest area / buffer circle area)
                if forest_area > 0 and circle_area > 0:
                    mai_value = buffer_level - (forest_area / circle_area)
                    valid_mai_count += 1
                else:
                    mai_value = -9999  # Invalid value

                mai_dict[point_id] = {
                    'mai': mai_value,
                    'forest_count': forest_count,
                    'total_count': total_count,
                    'forest_area': forest_area,
                    'circle_area': circle_area
                }

            print(f"Valid MAI calculations: {valid_mai_count}/{zonal_mem_layer.GetFeatureCount()}")

            # Create buffers with MAI
            if os.path.exists(output_buffer_with_mai):
                self.driver_shp.DeleteDataSource(output_buffer_with_mai)

            mai_ds = self.driver_shp.CreateDataSource(output_buffer_with_mai)

            # Use target coordinate system
            mai_layer = mai_ds.CreateLayer('buffer_mai', self.target_srs, ogr.wkbPolygon)

            # Copy fields
            feature_defn = buffer_layer.GetLayerDefn()
            for i in range(feature_defn.GetFieldCount()):
                field_defn = feature_defn.GetFieldDefn(i)
                mai_layer.CreateField(field_defn)

            # Add MAI-related fields
            mai_layer.CreateField(ogr.FieldDefn('MAI', ogr.OFTReal))
            mai_layer.CreateField(ogr.FieldDefn('ForCnt', ogr.OFTInteger))
            mai_layer.CreateField(ogr.FieldDefn('TotCnt', ogr.OFTInteger))
            mai_layer.CreateField(ogr.FieldDefn('ForArea', ogr.OFTReal))
            mai_layer.CreateField(ogr.FieldDefn('CirArea', ogr.OFTReal))

            # Get field definitions
            layer_defn = mai_layer.GetLayerDefn()
            mai_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 5).GetType()
            forcnt_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 4).GetType()
            totcnt_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 3).GetType()
            forarea_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 2).GetType()
            cirarea_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 1).GetType()

            # Copy features and add MAI values, only copy buffers with forest pixels
            mai_count = 0
            for feature in buffer_layer:
                try:
                    point_id = feature.GetField('ID') or 0

                    # Only process buffers with forest pixels
                    if point_id in mai_dict and mai_dict[point_id]['forest_count'] > 0:
                        new_feature = ogr.Feature(mai_layer.GetLayerDefn())
                        new_feature.SetGeometry(feature.GetGeometryRef().Clone())

                        # Copy original attributes
                        for i in range(feature_defn.GetFieldCount()):
                            field_name = feature_defn.GetFieldDefn(i).GetNameRef()
                            field_value = feature.GetField(field_name)
                            if field_value is not None:
                                new_feature.SetField(field_name, field_value)

                        # Add MAI values
                        self.safe_set_field(new_feature, 'MAI', mai_dict[point_id]['mai'], mai_field_type)
                        self.safe_set_field(new_feature, 'ForCnt', mai_dict[point_id]['forest_count'],
                                            forcnt_field_type)
                        self.safe_set_field(new_feature, 'TotCnt', mai_dict[point_id]['total_count'], totcnt_field_type)
                        self.safe_set_field(new_feature, 'ForArea', mai_dict[point_id]['forest_area'],
                                            forarea_field_type)
                        self.safe_set_field(new_feature, 'CirArea', mai_dict[point_id]['circle_area'],
                                            cirarea_field_type)

                        mai_layer.CreateFeature(new_feature)
                        new_feature = None
                        mai_count += 1

                        # Mark this point as processed
                        self.processed_points.add(point_id)

                except Exception as e:
                    print(f"Error calculating MAI: {e}")
                    continue

            buffer_ds = None
            mai_ds = None

            print(f"MAI calculation completed: {mai_count} features, {valid_mai_count} valid MAI values")
            return mai_count, mai_dict

        except Exception as e:
            print(f"calculate_mai_values error: {e}")
            raise

    def create_mai_points_with_buffer_area(self, points_shp, mai_dict, output_points, buffer_level, buffer_distance):
        """Create point features with MAI values and buffer area"""
        try:
            # Read original point file
            points_ds = ogr.Open(points_shp)
            points_layer = points_ds.GetLayer()
            srs = points_layer.GetSpatialRef()

            if os.path.exists(output_points):
                self.driver_shp.DeleteDataSource(output_points)

            output_ds = self.driver_shp.CreateDataSource(output_points)

            # Use target coordinate system
            output_layer = output_ds.CreateLayer('mai_points', self.target_srs, ogr.wkbPoint)

            # Copy fields
            feature_defn = points_layer.GetLayerDefn()
            for i in range(feature_defn.GetFieldCount()):
                field_defn = feature_defn.GetFieldDefn(i)
                output_layer.CreateField(field_defn)

            # Add MAI-related fields
            output_layer.CreateField(ogr.FieldDefn('MAI', ogr.OFTReal))
            output_layer.CreateField(ogr.FieldDefn('BufLevel', ogr.OFTInteger))
            output_layer.CreateField(ogr.FieldDefn('BufDist', ogr.OFTReal))  # Add buffer distance field
            output_layer.CreateField(ogr.FieldDefn('BufArea', ogr.OFTReal))  # Add buffer area field
            output_layer.CreateField(ogr.FieldDefn('ForCnt', ogr.OFTInteger))
            output_layer.CreateField(ogr.FieldDefn('TotCnt', ogr.OFTInteger))
            output_layer.CreateField(ogr.FieldDefn('ForArea', ogr.OFTReal))
            output_layer.CreateField(ogr.FieldDefn('CirArea', ogr.OFTReal))

            # Get field definitions
            layer_defn = output_layer.GetLayerDefn()
            mai_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 8).GetType()
            buflevel_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 7).GetType()
            bufdist_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 6).GetType()
            bufarea_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 5).GetType()
            forcnt_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 4).GetType()
            totcnt_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 3).GetType()
            forarea_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 2).GetType()
            cirarea_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 1).GetType()

            # Calculate buffer area
            buffer_area = math.pi * buffer_distance * buffer_distance

            # Create point features with MAI
            mai_point_count = 0
            for feature in points_layer:
                point_id = feature.GetField('ID') or 0

                # Only process points with MAI values
                if point_id in mai_dict:
                    new_feature = ogr.Feature(output_layer.GetLayerDefn())
                    new_feature.SetGeometry(feature.GetGeometryRef().Clone())

                    # Copy original attributes
                    for i in range(feature_defn.GetFieldCount()):
                        field_name = feature_defn.GetFieldDefn(i).GetNameRef()
                        field_value = feature.GetField(field_name)
                        if field_value is not None:
                            new_feature.SetField(field_name, field_value)

                    # Add MAI values and buffer attributes
                    self.safe_set_field(new_feature, 'MAI', mai_dict[point_id]['mai'], mai_field_type)
                    self.safe_set_field(new_feature, 'BufLevel', buffer_level, buflevel_field_type)
                    self.safe_set_field(new_feature, 'BufDist', buffer_distance, bufdist_field_type)
                    self.safe_set_field(new_feature, 'BufArea', buffer_area, bufarea_field_type)
                    self.safe_set_field(new_feature, 'ForCnt', mai_dict[point_id]['forest_count'], forcnt_field_type)
                    self.safe_set_field(new_feature, 'TotCnt', mai_dict[point_id]['total_count'], totcnt_field_type)
                    self.safe_set_field(new_feature, 'ForArea', mai_dict[point_id]['forest_area'], forarea_field_type)
                    self.safe_set_field(new_feature, 'CirArea', mai_dict[point_id]['circle_area'], cirarea_field_type)

                    output_layer.CreateFeature(new_feature)
                    new_feature = None
                    mai_point_count += 1

            points_ds = None
            output_ds = None

            print(f"Point features with MAI and buffer area created: {mai_point_count} points")
            return mai_point_count

        except Exception as e:
            print(f"create_mai_points_with_buffer_area error: {e}")
            raise

    def extract_intersected_points(self, points_shp, zonal_mem_layer, output_points, buffer_level):
        """Extract points intersecting with forest raster, only extract points with forest pixels"""
        try:
            # Get point IDs with intersection records
            intersected_ids = set()
            zonal_mem_layer.ResetReading()

            intersected_count = 0
            for feature in zonal_mem_layer:
                forest_count = feature.GetField('ForestCnt') or 0
                if forest_count > 0:  # Has forest intersection
                    point_id = feature.GetField('PointID') or 0
                    intersected_ids.add(point_id)
                    intersected_count += 1

            print(f"Found {intersected_count} points intersecting with forest")

            # Extract intersecting points
            points_ds = ogr.Open(points_shp)
            points_layer = points_ds.GetLayer()
            srs = points_layer.GetSpatialRef()

            if os.path.exists(output_points):
                self.driver_shp.DeleteDataSource(output_points)

            output_ds = self.driver_shp.CreateDataSource(output_points)

            # Use target coordinate system
            output_layer = output_ds.CreateLayer('points_intersect', self.target_srs, ogr.wkbPoint)

            # Copy fields
            feature_defn = points_layer.GetLayerDefn()
            for i in range(feature_defn.GetFieldCount()):
                field_defn = feature_defn.GetFieldDefn(i)
                output_layer.CreateField(field_defn)

            # Add buffer level field
            output_layer.CreateField(ogr.FieldDefn('BufLevel', ogr.OFTInteger))

            # Get field definition
            layer_defn = output_layer.GetLayerDefn()
            buflevel_field_type = layer_defn.GetFieldDefn(layer_defn.GetFieldCount() - 1).GetType()

            # Extract intersecting points
            extracted_count = 0
            for feature in points_layer:
                point_id = feature.GetField('ID') or 0
                if point_id in intersected_ids:
                    new_feature = ogr.Feature(output_layer.GetLayerDefn())
                    new_feature.SetGeometry(feature.GetGeometryRef().Clone())

                    for i in range(feature_defn.GetFieldCount()):
                        field_name = feature_defn.GetFieldDefn(i).GetNameRef()
                        field_value = feature.GetField(field_name)
                        if field_value is not None:
                            new_feature.SetField(field_name, field_value)

                    self.safe_set_field(new_feature, 'BufLevel', buffer_level, buflevel_field_type)
                    output_layer.CreateFeature(new_feature)
                    new_feature = None
                    extracted_count += 1

            points_ds = None
            output_ds = None

            print(f"Intersecting point extraction completed: {extracted_count} points")
            return extracted_count

        except Exception as e:
            print(f"extract_intersected_points error: {e}")
            raise

    def extract_non_intersected_points(self, points_shp, zonal_mem_layer, output_points):
        """Extract points not intersecting with forest raster (for next level buffers), exclude processed points"""
        try:
            # Get point IDs with intersection records
            intersected_ids = set()
            zonal_mem_layer.ResetReading()

            for feature in zonal_mem_layer:
                forest_count = feature.GetField('ForestCnt') or 0
                if forest_count > 0:  # Has forest intersection
                    point_id = feature.GetField('PointID') or 0
                    intersected_ids.add(point_id)

            # Extract non-intersecting points
            points_ds = ogr.Open(points_shp)
            points_layer = points_ds.GetLayer()
            srs = points_layer.GetSpatialRef()

            if os.path.exists(output_points):
                self.driver_shp.DeleteDataSource(output_points)

            output_ds = self.driver_shp.CreateDataSource(output_points)

            # Use target coordinate system
            output_layer = output_ds.CreateLayer('points_non_intersect', self.target_srs, ogr.wkbPoint)

            # Copy fields
            feature_defn = points_layer.GetLayerDefn()
            for i in range(feature_defn.GetFieldCount()):
                field_defn = feature_defn.GetFieldDefn(i)
                output_layer.CreateField(field_defn)

            # Extract non-intersecting points, exclude processed points
            non_intersected_count = 0
            for feature in points_layer:
                point_id = feature.GetField('ID') or 0
                # Only extract non-intersecting and unprocessed points
                if point_id not in intersected_ids and point_id not in self.processed_points:
                    new_feature = ogr.Feature(output_layer.GetLayerDefn())
                    new_feature.SetGeometry(feature.GetGeometryRef().Clone())

                    for i in range(feature_defn.GetFieldCount()):
                        field_name = feature_defn.GetFieldDefn(i).GetNameRef()
                        field_value = feature.GetField(field_name)
                        if field_value is not None:
                            new_feature.SetField(field_name, field_value)

                    output_layer.CreateFeature(new_feature)
                    new_feature = None
                    non_intersected_count += 1

            points_ds = None
            output_ds = None

            print(f"Non-intersecting point extraction completed: {non_intersected_count} points")
            return non_intersected_count

        except Exception as e:
            print(f"extract_non_intersected_points error: {e}")
            raise

    def merge_points(self, point_files, output_file):
        """Merge multiple point files"""
        try:
            print(f"Starting to merge {len(point_files)} point files...")

            if os.path.exists(output_file):
                self.driver_shp.DeleteDataSource(output_file)

            # Create output file
            out_ds = self.driver_shp.CreateDataSource(output_file)

            # Use target coordinate system
            out_layer = out_ds.CreateLayer('merged_points', self.target_srs, ogr.wkbPoint)

            # Use first file's layer definition
            first_ds = ogr.Open(point_files[0])
            first_layer = first_ds.GetLayer()
            layer_defn = first_layer.GetLayerDefn()

            # Copy field definitions
            for i in range(layer_defn.GetFieldCount()):
                field_defn = layer_defn.GetFieldDefn(i)
                out_layer.CreateField(field_defn)

            # Merge features from all point files
            total_features = 0
            for point_file in point_files:
                if not os.path.exists(point_file):
                    print(f"Warning: File does not exist: {point_file}")
                    continue

                ds = ogr.Open(point_file)
                layer = ds.GetLayer()

                for feature in layer:
                    out_feature = ogr.Feature(out_layer.GetLayerDefn())
                    out_feature.SetGeometry(feature.GetGeometryRef().Clone())

                    # Copy attributes
                    for i in range(layer_defn.GetFieldCount()):
                        field_name = layer_defn.GetFieldDefn(i).GetNameRef()
                        field_value = feature.GetField(field_name)
                        if field_value is not None:
                            out_feature.SetField(field_name, field_value)

                    out_layer.CreateFeature(out_feature)
                    out_feature = None
                    total_features += 1

                ds = None

            out_ds = None
            print(f"Point file merging completed: {total_features} features")
            return total_features

        except Exception as e:
            print(f"merge_points error: {e}")
            raise

    def points_to_raster(self, points_shp, output_tif, reference_raster, field_name='MAI', pixel_size=None):
        """Convert point features to raster, using specified field as raster value"""
        try:
            print(f"Converting point features to raster, using field: {field_name}")

            # Read reference raster information
            ref_data, ref_proj, ref_geotrans, ref_width, ref_height = self.read_img_data(reference_raster)

            # If pixel size is specified, adjust output raster dimensions
            if pixel_size is not None:
                # Calculate new raster dimensions
                x_min = ref_geotrans[0]
                y_max = ref_geotrans[3]
                x_max = x_min + ref_width * ref_geotrans[1]
                y_min = y_max + ref_height * ref_geotrans[5]

                new_width = int((x_max - x_min) / pixel_size)
                new_height = int((y_max - y_min) / pixel_size)

                # Create new geotransform parameters
                new_geotrans = (x_min, pixel_size, 0, y_max, 0, -pixel_size)
            else:
                new_width = ref_width
                new_height = ref_height
                new_geotrans = ref_geotrans

            # Create output raster
            driver = gdal.GetDriverByName("GTiff")
            out_ds = driver.Create(output_tif, new_width, new_height, 1, gdal.GDT_Float32)
            out_ds.SetGeoTransform(new_geotrans)
            out_ds.SetProjection(self.target_srs.ExportToWkt())  # Use target coordinate system

            # Set NoData value
            band = out_ds.GetRasterBand(1)
            band.SetNoDataValue(-9999)
            band.Fill(-9999)

            # Open point file
            points_ds = ogr.Open(points_shp)
            points_layer = points_ds.GetLayer()

            # Rasterize - using point features' MAI values
            gdal.RasterizeLayer(out_ds, [1], points_layer,
                                options=[f"ATTRIBUTE={field_name}"])

            points_ds = None
            out_ds = None

            print(f"Point to raster conversion completed: {output_tif}")
            return True

        except Exception as e:
            print(f"points_to_raster error: {e}")
            return False

    def process_time_period(self, original_raster, new_raster, output_dir, year_period, buffer_params):
        """Process MAI calculation for single time period - modified to use custom buffer parameters"""
        print(f"\nStarting to process period: {year_period}")

        # Reset processed points set
        self.processed_points = set()

        try:
            # Create output directory structure
            buffers_dir, points_dir, tables_dir, mai_dir, reprojected_dir = self.create_output_structure(output_dir,
                                                                                                         year_period)

            # Create temporary directory
            temp_dir = os.path.join(output_dir, year_period, 'temp')
            if not os.path.exists(temp_dir):
                os.makedirs(temp_dir)

            # Step 0: Check and reproject input rasters to target coordinate system
            print("Step 0: Checking and reprojecting input rasters to CGCS2000 3 Degree GK CM 108E...")
            original_raster_reprojected = self.check_and_reproject(original_raster, temp_dir, year_period, 'original')
            new_raster_reprojected = self.check_and_reproject(new_raster, temp_dir, year_period, 'new')

            # Update subsequent processing to use reprojected files
            original_raster = original_raster_reprojected
            new_raster = new_raster_reprojected

            # Steps 1-2: Extract newly changed pixels
            print("Steps 1-2: Extracting changed pixels...")
            new_data, proj, geotrans, width, height = self.read_img_data(new_raster)
            original_data, _, _, _, _ = self.read_img_data(original_raster)

            # Debug information: check forest distribution in both periods
            print(f"Original period forest pixels: {np.sum(original_data == 1)}")
            print(f"New period forest pixels: {np.sum(new_data == 1)}")

            # Create change raster (later period = 1, earlier period = 0)
            change_raster = np.where((new_data == 1) & (original_data == 0), 1, 0)
            change_count = np.sum(change_raster == 1)
            print(f"Detected number of changed pixels: {change_count}")

            # Save change raster to temporary file, using target coordinate system
            change_raster_path = os.path.join(temp_dir, 'change_raster.tif')
            self.write_img(change_raster_path, proj, geotrans, change_raster)

            # If number of changed pixels is 0, skip subsequent processing
            if change_count == 0:
                print(f"Warning: No changed pixels detected in period {year_period}, skipping processing")
                return []

            # Steps 3-4: Extract raster with value 1 and convert to point vector
            print("Steps 3-4: Converting to point vector...")
            base_points_shp = os.path.join(temp_dir, 'all_change_points.shp')
            point_count = self.raster_to_point(change_raster_path, base_points_shp, value=1)
            print(f"Found {point_count} change points")

            if point_count == 0:
                print(f"Warning: No change points in period {year_period}, skipping processing")
                return []

            # Multi-level buffer calculation - using custom parameters
            current_points = base_points_shp
            all_results = []
            mai_point_files = []  # Store all point files with MAI

            # Modified: use custom buffer parameters
            buffer_levels = buffer_params['buffer_levels']

            for level in range(1, buffer_levels + 1):
                print(f"\nProcessing level {level} buffer...")

                try:
                    # Calculate buffer distance - using base radius multiplied by level
                    base_buffer_distance = buffer_params['base_buffer_distance']
                    buffer_distance = base_buffer_distance * level

                    # Steps 5-6: Create buffers
                    print("Steps 5-6: Creating buffers...")
                    buffer_shp = os.path.join(buffers_dir, f'buffer_level_{level}.shp')
                    buffer_count = self.create_buffer(current_points, buffer_shp, buffer_distance, level)

                    if buffer_count == 0:
                        print(f"Warning: Level {level} buffer creation failed, skipping this level")
                        continue

                    # Step 7: Calculate buffer area
                    print("Step 7: Calculating buffer area...")
                    self.calculate_buffer_area(buffer_shp)

                    # Check spatial reference consistency
                    print("Checking spatial reference consistency...")
                    spatial_consistent = self.check_spatial_reference(buffer_shp, original_raster)

                    if not spatial_consistent:
                        print("Warning: Spatial reference inconsistent, may affect statistical results")

                    # Step 8: Precise buffer internal detection
                    print("Step 8: Precise buffer internal detection...")
                    zonal_mem_ds, zonal_mem_layer = self.zonal_statistics_precise(buffer_shp, original_raster, level)

                    # Save statistics table
                    zonal_csv = os.path.join(tables_dir, f'zonal_level_{level}.csv')
                    self.save_zonal_table_as_csv(zonal_mem_layer, zonal_csv)

                    # Check statistical results
                    forest_buffer_count = 0
                    zonal_mem_layer.ResetReading()
                    for feature in zonal_mem_layer:
                        if feature.GetField('ForestCnt') > 0:
                            forest_buffer_count += 1

                    print(f"Number of buffers with forest pixels: {forest_buffer_count}/{buffer_count}")

                    # Steps 9-10: Calculate MAI values
                    print("Steps 9-10: Calculating MAI values...")
                    buffer_with_mai = os.path.join(buffers_dir, f'buffer_level_{level}_with_mai.shp')
                    mai_count, mai_dict = self.calculate_mai_values(buffer_shp, zonal_mem_layer, buffer_with_mai, level)

                    # Step 11: Create point features with MAI values and buffer area
                    print("Step 11: Creating point features with MAI values and buffer area...")
                    mai_points_shp = os.path.join(points_dir, f'mai_points_level_{level}.shp')
                    mai_point_count = self.create_mai_points_with_buffer_area(current_points, mai_dict, mai_points_shp,
                                                                              level, buffer_distance)

                    if os.path.exists(mai_points_shp):
                        mai_point_files.append(mai_points_shp)

                    # Step 12: Extract intersecting points
                    print("Step 12: Extracting intersecting points...")
                    year_suffix = year_period.split('-')[-1]  # Get year, e.g., 1990
                    points_output = os.path.join(points_dir, f'f{year_suffix}_pointintersect{level}.shp')
                    intersected_count = self.extract_intersected_points(current_points, zonal_mem_layer, points_output,
                                                                        level)

                    print(f"Intersecting point extraction completed: {intersected_count} points")

                    # Prepare non-intersecting points for next level
                    if level < buffer_levels and intersected_count < buffer_count:
                        next_points = os.path.join(temp_dir, f'points_level_{level + 1}.shp')
                        non_intersected_count = self.extract_non_intersected_points(current_points, zonal_mem_layer,
                                                                                    next_points)
                        current_points = next_points
                        print(f"Prepared {non_intersected_count} non-intersecting points for next level")

                        if non_intersected_count == 0:
                            print(f"All points have intersections, stopping subsequent buffer calculations")
                            break
                    else:
                        print(f"All points have been processed, stopping subsequent buffer calculations")
                        break

                    print(f"Level {level} buffer completed: {buffer_count} buffers, {intersected_count} intersecting points")

                    # Record results
                    all_results.append({
                        'level': level,
                        'buffer_count': buffer_count,
                        'intersected_count': intersected_count,
                        'buffer_file': buffer_with_mai,
                        'points_file': points_output,
                        'mai_points_file': mai_points_shp,
                        'table_csv': zonal_csv
                    })

                    # Clean up memory
                    zonal_mem_ds = None

                except Exception as e:
                    print(f"Error processing level {level} buffer: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            # Merge point features and generate MAI raster
            if mai_point_files:
                print("\nMerging point features and generating MAI raster...")

                # Merge point features from all levels
                merged_points = os.path.join(mai_dir, f'merged_mai_points_{year_period}.shp')
                self.merge_points(mai_point_files, merged_points)

                # Convert merged point features to raster
                mai_raster = os.path.join(mai_dir, f'MAI_{year_period}.tif')
                success = self.points_to_raster(merged_points, mai_raster, original_raster, 'MAI')

                if success:
                    print(f"MAI raster saved to: {mai_raster}")

                    # Create MAI TIFF centralized storage directory (all years together)
                    mai_tif_central_dir = os.path.join(output_dir, "MAI_TIF_Central")
                    if not os.path.exists(mai_tif_central_dir):
                        os.makedirs(mai_tif_central_dir)

                    # Copy MAI TIFF file to centralized storage directory
                    mai_tif_central = os.path.join(mai_tif_central_dir, f'MAI_{year_period}.tif')
                    shutil.copy2(mai_raster, mai_tif_central)
                    print(f"MAI TIFF file copied to centralized directory: {mai_tif_central}")
                else:
                    print(f"MAI raster generation failed")
            else:
                print("Warning: No valid point files found for merging")

            # Clean up temporary files
            try:
                shutil.rmtree(temp_dir)
            except:
                pass

            print(f"Period {year_period} processing completed")
            return all_results

        except Exception as e:
            print(f"Serious error processing period {year_period}: {e}")
            import traceback
            traceback.print_exc()
            return []


def main():
    calculator = MAIBufferCalculator()

    # Path configuration
    original_data_path = r"F:\MAI\orgin"
    new_data_path = r"F:\MAI\Change"
    output_dir = r"F:\MAI\Result_Buffer_Final_point_2"

    # Custom buffer parameters - modified to use base radius multiplied by level
    buffer_params = {
        'buffer_levels': 5,  # Number of buffer levels (now includes levels 4 and 5)
        'base_buffer_distance': 45,  # Base buffer radius
    }

    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Create MAI TIFF centralized storage directory
    mai_tif_central_dir = os.path.join(output_dir, "MAI_TIF_Central")
    if not os.path.exists(mai_tif_central_dir):
        os.makedirs(mai_tif_central_dir)
        print(f"Created MAI TIFF centralized storage directory: {mai_tif_central_dir}")

    # Data file correspondence
    time_periods = [
        {'original': 'RF1986.tif', 'new': 'RF1986-RF1990.tif', 'period': '1986-1990'},
        {'original': 'RF1990.tif', 'new': 'RF1990-RF1995.tif', 'period': '1990-1995'},
        {'original': 'RF1995.tif', 'new': 'RF1995-RF2000.tif', 'period': '1995-2000'},
        {'original': 'RF2000.tif', 'new': 'RF2000-RF2005.tif', 'period': '2000-2005'},
        {'original': 'RF2005.tif', 'new': 'RF2005-RF2010.tif', 'period': '2005-2010'},
        {'original': 'RF2010.tif', 'new': 'RF2010-RF2015.tif', 'period': '2010-2015'},
        {'original': 'RF2015.tif', 'new': 'RF2015-RF2020.tif', 'period': '2015-2020'},
        {'original': 'RF2020.tif', 'new': 'RF2020-RF2025.tif', 'period': '2020-2025'}
        # More periods can be added
        # {'original': 'RF1990.tif', 'new': 'RF1990-RF1995.tif', 'period': '1990-1995'},
        # {'original': 'RF1995.tif', 'new': 'RF1995-RF2000.tif', 'period': '1995-2000'},
    ]

    # Process all periods
    final_results = {}

    for period_info in time_periods:
        period = period_info['period']

        original_file = os.path.join(original_data_path, period_info['original'])
        new_file = os.path.join(new_data_path, period_info['new'])

        # Check if files exist
        if not os.path.exists(original_file):
            print(f"Warning: Original file does not exist: {original_file}")
            continue
        if not os.path.exists(new_file):
            print(f"Warning: New file does not exist: {new_file}")
            continue

        try:
            results = calculator.process_time_period(
                original_file,
                new_file,
                output_dir,
                period,
                buffer_params  # Pass custom buffer parameters
            )

            final_results[period] = results
            print(f"✓ Completed period: {period}")

        except Exception as e:
            print(f"✗ Error processing {period}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Output buffer radius information
    print(f"\nBuffer radius configuration:")
    for level in range(1, buffer_params['buffer_levels'] + 1):
        buffer_distance = buffer_params['base_buffer_distance'] * level
        print(f"  Level {level} buffer radius: {buffer_distance} meters")

    # Output final result summary
    print("\n" + "=" * 50)
    print("Final Result Summary")
    print("=" * 50)

    for period, results in final_results.items():
        print(f"\nPeriod: {period}")
        if results:
            for result in results:
                print(f"  Level {result['level']} buffer:")
                print(f"    - Number of buffers: {result['buffer_count']}")
                print(f"    - Number of intersecting points: {result['intersected_count']}")
                print(f"    - Buffer file: {os.path.basename(result['buffer_file'])}")
                print(f"    - Point file: {os.path.basename(result['points_file'])}")
                print(f"    - MAI point file: {os.path.basename(result['mai_points_file'])}")
                print(f"    - Statistics table (CSV): {os.path.basename(result['table_csv'])}")
        else:
            print("  No valid results")

    print(f"\nAll processing completed!")
    print(f"Results saved to: {output_dir}")
    print(f"MAI TIFF files centrally saved to: {mai_tif_central_dir}")


if __name__ == "__main__":
    main()